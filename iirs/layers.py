"""Building blocks that both networks share: rounding to INT8, memory between strips, attention.

How the image is cut (as on the satellite)
    A strip has 8 new lines and 8 look-ahead lines. Only the 8 new lines are given out; the look-ahead lines come again as new lines of the next strip.
    From earlier strips a layer may only use what it has kept: a few full lines, or averages over 4 x 4 pixels of the last 48 lines.
Shapes
    (B, S, R, W, C) = images in the batch, strips, 16 rows of a strip, pixels across, channels.
    In training all strips of a crop are computed at once (memory = None): "the strip before" is then simply the neighbour in S.
    On board there is one strip at a time, and `memory` is a dictionary that carries what was kept from call to call. Both give the same numbers.
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIP, AHEAD, ROWS, PAST = 8, 8, 16, 6                                   # PAST = 6 strips = 48 lines
AREA, WINDOW = 64, 8


# ------------------------------------------------------------------ rounding to INT8

def through(x):
    """Round, but let gradients pass as if nothing had happened (needed for retraining with rounding)."""
    return x + (torch.round(x) - x).detach()


class Round(nn.Module):
    """A place where numbers are cut to 8 bits. off: nothing happens. watch: remember the largest values. int8: round."""

    def __init__(self, bits=8):
        super().__init__()
        self.levels, self.mode = 2 ** (bits - 1) - 1, "off"
        self.register_buffer("top", torch.tensor(0.0))

    def forward(self, x):
        if self.mode == "watch":
            flat = x.detach().abs().float().flatten()
            flat = flat[::flat.numel() // 200_000 + 1]
            self.top = torch.maximum(self.top, torch.quantile(flat, 0.9995))
        if self.mode != "int8":
            return x
        step = self.top.clamp_min(1e-8) / self.levels
        return through((x / step).clamp(-self.levels, self.levels)) * step


def round_weight(w):
    step = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127     # one scale per output channel
    step = step.reshape(-1, *[1] * (w.dim() - 1))
    return through(w / step) * step


class Linear(nn.Linear):
    rounded = False

    def forward(self, x):
        return F.linear(x, round_weight(self.weight) if self.rounded else self.weight, self.bias)


class Conv(nn.Conv2d):
    """3 x 3 convolution without padding of its own; see conv_rows."""
    rounded = False

    def __init__(self, a, b, dilation=1, groups=1):
        super().__init__(a, b, 3, dilation=dilation, groups=groups)

    def forward(self, x):
        return self._conv_forward(x, round_weight(self.weight) if self.rounded else self.weight, self.bias)


def set_mode(net, mode):
    for m in net.modules():
        if isinstance(m, Round):
            m.mode = mode
        if isinstance(m, (Linear, Conv)):
            m.rounded = mode == "int8"


# ------------------------------------------------------------------ memory between strips

def previous(new, n, memory, key):
    """The last n lines of the strip before. new = the 8 new lines (B, S, 8, W, C)."""
    last = new[:, :, STRIP - n:]
    kept = None if memory is None else memory.get(key)
    if memory is not None:
        memory[key] = last[:, -1:]
    if kept is not None and new.shape[1] == 1:                           # one strip at a time, as on a satellite: nothing to put together
        return kept
    return torch.cat([torch.zeros_like(last[:, :1]) if kept is None else kept, last[:, :-1]], 1)


def history(new, memory, key):
    """The averaged rows of the six strips before. new = averaged rows of this strip's new lines (B, S, 2, W/4, C) -> (B, S, 12, W/4, C)."""
    kept = None if memory is None else memory.get(key)
    if kept is None:
        kept = new.new_zeros(new.shape[0], PAST, *new.shape[2:])
    t = torch.cat([kept, new], 1)
    if memory is not None:
        memory[key] = t[:, -PAST:]
    if new.shape[1] == 1:
        return kept.flatten(1, 2)[:, None]
    return torch.cat([t[:, i:i + new.shape[1]] for i in range(PAST)], 2)


def conv_rows(conv, x, memory, key):
    """Convolution on strips: lines above come from the strip before, below the strip there is nothing."""
    d = conv.dilation[0]
    y = torch.cat([previous(x[:, :, :STRIP], d, memory, key), x], 2)
    b, s, r, w, c = y.shape
    y = conv(F.pad(y.reshape(b * s, r, w, c).permute(0, 3, 1, 2), (d, d, 0, d)))
    return y.permute(0, 2, 3, 1).reshape(b, s, r - d, w, -1)


# ------------------------------------------------------------------ attention

class Good:
    """p_j, the number of good pixels behind each token, and what every attention needs from it. All blocks ask for the same, so it is computed once per strip."""

    def __init__(self, p):
        alive, log = (p > 0).to(p.dtype), torch.log(p.clamp_min(1e-3))
        self.p = p                                                       # (windows, tokens)
        self.log = (log - log.amax(-1, keepdim=True)) * alive            # a constant changes nothing in a softmax, and small numbers are more exact in 16 bits
        self.off = (alive - 1) * 1e4                                     # no good pixel: far below everything else. -50 was not enough, in a trained network living tokens can be at -80
        self.any = alive.amax(-1)[:, None, None, None]


class Attention(nn.Module):
    """A_ij = softmax_j(q_i k_j / sqrt(d) + b_ij + beta log p_j)      kind = "softmax"
       A_ij = p_j / n * max(q_i k_j / sqrt(d) + b_ij, 0)              kind = "relu", no exponential and no division by a sum
    p_j = number of good pixels behind token j. Tokens with p_j = 0 get no weight. conditioned = False hides p_j from the network."""
    # True: the fast version for graphics cards, see in_one_go. On a processor it brings nothing. IIRS_FUSED=0 in the environment turns it off
    fused = torch.cuda.is_available() and os.environ.get("IIRS_FUSED", "1") != "0"

    def __init__(self, c, heads, kind="softmax", conditioned=True, largest=1.0):
        super().__init__()
        self.heads, self.kind, self.conditioned, self.largest = heads, kind, conditioned, largest
        self.q, self.k, self.v = Linear(c, c, bias=False), Linear(c, c, bias=False), Linear(c, c, bias=False)
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.rq, self.rk, self.rv, self.rw = Round(), Round(), Round(), Round()

    def split(self, t):
        n, m, c = t.shape
        return t.reshape(n, m, self.heads, c // self.heads).transpose(1, 2)

    def forward(self, ask, tokens, good, bias=0.0):
        if self.kind == "softmax" and self.rw.mode == "off" and Attention.fused:
            try:
                return self.in_one_go(ask, tokens, good, bias)
            except RuntimeError as e:                                    # a card without it: go on with the plain version instead of stopping
                if "out of memory" in str(e).lower():
                    raise
                print("The fast attention does not run here, the plain one is used:", str(e).splitlines()[0], flush=True)
                Attention.fused = False
        limit = None if torch.is_grad_enabled() else 512                 # without training: small portions, to save memory
        if limit and len(ask) > limit:
            return torch.cat([self.part(a, t, p, bias) for a, t, p in zip(ask.split(limit), tokens.split(limit), good.p.split(limit))])
        return self.part(ask, tokens, good.p, bias)

    def in_one_go(self, ask, tokens, good, bias):
        """The same numbers as `part`, but PyTorch computes them without ever writing the matrix A to memory. Reading and writing A about ten times
        takes much time on a graphics card, although it does not count as an operation.
        The term beta log p_j belongs to token j alone, so it can travel in one more channel:  [q, 1] . [k, x_j sqrt(d)] / sqrt(d) = q . k / sqrt(d) + x_j"""
        q, k, v = self.split(self.rq(self.q(ask))), self.split(self.rk(self.k(tokens))), self.split(self.rv(self.v(tokens)))
        n, h, m, d = k.shape
        x = (good.off + self.beta * good.log if self.conditioned else good.off) * math.sqrt(d)
        extra = 8 - d % 8                                                # one channel is enough, but the fast programs want a multiple of 8, for v as well
        q = F.pad(q, (0, extra), value=1.0)
        k = torch.cat([k, F.pad(x[:, None, :, None], (0, extra - 1)).expand(n, h, m, extra).to(k.dtype)], -1)
        v = F.pad(v, (0, -d % 8)) if d % 8 else v
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None].to(q.dtype) if torch.is_tensor(bias) else None, scale=1 / math.sqrt(d))[..., :d]
        return (o * good.any).transpose(1, 2).reshape(ask.shape)

    def part(self, ask, tokens, p, bias):
        q, k, v = self.split(self.rq(self.q(ask))), self.split(self.rk(self.k(tokens))), self.split(self.rv(self.v(tokens)))
        s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias
        ok = (p > 0)[:, None, None]
        if self.kind == "softmax":
            if self.conditioned:
                s = s + self.beta * torch.log(p.clamp_min(1e-3))[:, None, None]
            w = torch.softmax(s.float().masked_fill(~ok, -1e4), -1) * ok.any(-1, keepdim=True)
        else:
            w = torch.relu(s) * (p / self.largest if self.conditioned else p > 0)[:, None, None] / k.shape[-2]
        o = self.rw(w).to(v.dtype) @ v
        return o.transpose(1, 2).reshape(ask.shape)
