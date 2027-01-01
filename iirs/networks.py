"""The two networks that are compared. Same input, same output, same cost.

QMCAN   the proposed network: window attention, coarse cross-attention, spectral cross-attention, mixed with weights that follow the noise level
CNN     plain 3 x 3 convolutions, some of them widened

Input   summary images before and after the linear stage, mask of filled values, band-group tokens, strength of the summary images
Output  the error that is still in the 12 summary images of the linear result, at most 6 noise strengths
"""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from iirs.linear import K
from iirs.layers import (STRIP, ROWS, PAST, AREA, WINDOW, Linear, Conv, Round, Good, Attention, previous, history, conv_rows)


@dataclass
class Options:
    net: str = "qmcan"           # qmcan or cnn
    channels: int = 64
    blocks: int = 6              # for the cnn this is replaced by the number of layers that gives the same cost
    heads: int = 4
    kind: str = "softmax"        # softmax or relu
    tokens: int = 336            # 84, 168 or 336 averaged tokens
    ahead: int = 8               # 0, 4 or 8 look-ahead lines
    conditioned: bool = True     # False: the network does not see how reliable a token is, nor the noise level
    without: str = ""            # window, coarse or spectral: leave one attention out
    layers: int = 0              # cnn only; 0 = choose for equal cost


POOLS = {336: ((1, 1), (2, 2), (4, 4)), 168: ((1, 2), (2, 4), (4, 8)), 84: ((2, 2), (4, 4), (8, 8))}      # in units of 4 pixels (rows, columns)


def to_strips(x):
    """(B, H, W, C) with H = 8 S + 8 -> (B, S, 16, W, C). Neighbouring strips share 8 lines."""
    s = x.shape[1] // STRIP - 1
    rows = torch.arange(s, device=x.device)[:, None] * STRIP + torch.arange(ROWS, device=x.device)
    return x[:, rows]


class Base(nn.Module):
    """What both networks have in common: how they look at the input and how they give out the result."""

    def __init__(self, o):
        super().__init__()
        self.o, c = o, o.channels
        self.stem, self.head = Conv(3 * K + 1, c), Conv(c, K)
        self.film = nn.Linear(K, 2 * c)                                  # the noise level sets gain and offset of the first layer
        self.skip = nn.Parameter(torch.zeros(2 * K, K))
        self.r_in, self.r_out = Round(16), Round()
        self.register_buffer("seen", (torch.arange(ROWS) < STRIP + o.ahead).float()[:, None, None], persistent=False)          # which lines of a strip have arrived
        nn.init.normal_(self.film.weight, std=0.01); nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.head.weight, std=0.003); nn.init.zeros_(self.head.bias)

    def start(self, raw, strength, memory):
        """raw: (B, S, 16, W, 25) = 12 noisy images, 12 images of the linear result, share of filled values."""
        both, mask = raw[..., :2 * K], raw[..., 2 * K:]
        seen = self.seen.expand_as(mask)
        good = seen * (1 - (mask * 4).clamp(0, 0.95))                    # how far a pixel can be trusted; 0 = not received yet
        both = both * seen
        x = torch.cat([both * good, good], -1)
        x = torch.cat([previous(x[:, :, :STRIP], 2, memory, "raw"), x], 2)
        b, s, r, w, c = x.shape
        mean = F.avg_pool2d(x.reshape(b * s, r, w, c).permute(0, 3, 1, 2), 5, 1, 2).permute(0, 2, 3, 1).reshape(b, s, r, w, c)[:, :, 2:]
        near = (both - mean[..., :-1] / mean[..., -1:].clamp_min(1e-3)).clamp(-6, 6) / 2 * seen          # difference from the 5 x 5 pixels around
        a = strength[:, None, None, None]
        h = conv_rows(self.stem, self.r_in(torch.cat([both[..., K:] / a, near, mask * 8 * seen], -1)), memory, "stem")
        level = torch.log(strength) / 3
        if self.o.conditioned:
            gain, offset = self.film(level)[:, None, None, None].chunk(2, -1)
            h = h * (1 + gain) + offset
        return h, near[:, :, :STRIP], good if self.o.conditioned else seen, level

    def finish(self, h, near, memory):
        out = conv_rows(self.head, self.r_out(torch.relu(h)), memory, "head")[:, :, :STRIP]
        out = (out + near @ self.skip).clamp(-6, 6)
        b, s, r, w, c = out.shape
        return out.reshape(b, s * r, w, c)

    def forward(self, raw, strength, tokens, token_ok, wave, memory=None):
        """All arguments are cut into strips already (to_strips; tokens: cell_strips)."""
        h, near, good, level = self.start(raw, strength, memory)
        return self.finish(self.body(h, good, level, tokens, token_ok, wave, memory), near, memory)


def cell_strips(t):
    """(B, H/8, W/8, ...) -> (B, S, 2, W/8, ...): the row of cells of the new lines and the one of the look-ahead lines."""
    return torch.stack([t[:, :-1], t[:, 1:]], 2)


class CNN(Base):
    def __init__(self, o):
        super().__init__(o)
        self.layers = nn.ModuleList(Conv(o.channels, o.channels, dilation=(1, 2, 4, 8)[i % 4]) for i in range(o.layers))
        self.rounds = nn.ModuleList(Round() for _ in self.layers)

    def body(self, h, good, level, tokens, token_ok, wave, memory):
        for i, (conv, r) in enumerate(zip(self.layers, self.rounds)):
            h = h + 0.5 * conv_rows(conv, r(torch.relu(h)), memory, f"c{i}")
        return h


def pooled(t):
    """Sums over 4 x 4 pixels."""
    b, s, r, w, c = t.shape
    return t.reshape(b, s, r // 4, 4, w // 4, 4, c).sum((3, 5))


def windows(t):
    """(B, S, R, W, C) -> (number of 8 x 8 windows, 64, C)"""
    b, s, r, w, c = t.shape
    return t.reshape(b * s, r // WINDOW, WINDOW, w // WINDOW, WINDOW, c).transpose(2, 3).reshape(-1, WINDOW ** 2, c)


def sides(w, moved):
    """Pixels to add on the left and on the right, so that the width can be cut into areas of 64 pixels, and the number of areas."""
    left = AREA // 2 if moved else 0
    right = -(w + left) % AREA
    return left, right, (w + left + right) // AREA


def wide_tokens(t, moved, pools):
    """Sums over 4 pixels of 64 lines (B, S, 16, W/4, C) -> sums over larger squares for each 64 x 64 area (B S areas, tokens, C)"""
    b, s, _, w, c = t.shape
    left, right, areas = sides(4 * w, moved)
    t = F.pad(t, (0, 0, left // 4, right // 4)) if left + right else t
    f = lambda r, k: t.reshape(b * s, 16 // r, r, areas, 16 // k, k, c).sum((2, 5)).transpose(1, 2).reshape(b * s * areas, -1, c)
    return torch.cat([f(r, k) for r, k in pools], 1)


def twice(t):
    """Every value for 2 x 2 pixels."""
    b, s, r, w, c = t.shape
    return t[:, :, :, None, :, None].expand(b, s, r, 2, w, 2, c).reshape(b, s, 2 * r, 2 * w, c)


class Block(nn.Module):
    def __init__(self, o, index):
        super().__init__()
        c, self.o, self.i, self.shifted = o.channels, o, index, index % 2 == 1
        make = lambda largest: Attention(c, o.heads, o.kind, o.conditioned, largest)
        self.window, self.coarse, self.spectral = make(1.0), make(16.0 * 64), make(1.0)
        self.place = nn.Parameter(torch.zeros(o.heads, 2 * WINDOW - 1, 2 * WINDOW - 1))
        self.reach = nn.Parameter(torch.tensor([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]]).repeat(o.heads // 2, 1))          # how fast the weight falls with distance
        self.level = nn.Parameter(torch.zeros(o.heads, 3))
        self.mix, self.mix_level = nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(K, 3))
        self.out, self.up, self.down = Linear(c, c), Linear(c, 2 * c), Linear(2 * c, c)
        self.deep = Conv(2 * c, 2 * c, groups=2 * c)
        self.r = nn.ModuleList(Round() for _ in range(5))
        for m in (self.out, self.down):
            nn.init.normal_(m.weight, std=0.3 / m.in_features ** 0.5); nn.init.zeros_(m.bias)
        ij = torch.cartesian_prod(torch.arange(WINDOW), torch.arange(WINDOW))
        self.register_buffer("pair", (ij[:, None] - ij[None]) + WINDOW - 1, persistent=False)
        ask = torch.cartesian_prod(torch.arange(ROWS // 2) * 2 + 1 + PAST * STRIP, torch.arange(AREA // 2) * 2 + 1).float()
        far, of = [], []
        for n, (r, k) in enumerate(POOLS[o.tokens]):
            t = torch.cartesian_prod((torch.arange(16 // r) + 0.5) * 4 * r, (torch.arange(16 // k) + 0.5) * 4 * k)
            far.append(((ask[:, None] - t[None]) ** 2).sum(-1) / 32 ** 2); of += [n] * len(t)
        self.register_buffer("far", torch.cat(far, 1), persistent=False)
        self.register_buffer("of", torch.tensor(of), persistent=False)

    def look_near(self, x, good, memory):
        """8 x 8 windows. In every second block they are moved by 4 pixels and 4 lines, so no border stays in the same place."""
        b, s, r, w, c = x.shape
        if self.shifted:
            x = F.pad(torch.cat([previous(x[:, :, :STRIP], 4, memory, f"w{self.i}"), x], 2), (0, 0, 4, 4, 0, 4))
        t, m, n = windows(x), x.shape[2] // WINDOW, x.shape[3] // WINDOW
        o = self.window(t, t, good, self.place[:, self.pair[..., 0], self.pair[..., 1]])
        o = o.reshape(b * s, m, n, WINDOW, WINDOW, c).transpose(2, 3).reshape(b, s, m * WINDOW, n * WINDOW, c)
        return o[:, :, 4:4 + r, 4:4 + w] if self.shifted else o

    def look_wide(self, x, ask, pixels, good, memory):
        """Averages over 4, 8 and 16 pixels from an area of 64 x 64 pixels: 48 earlier lines and the 16 lines of the strip."""
        b, s, r, w, c = x.shape
        total = pooled(x * pixels)
        total = torch.cat([history(total[:, :, :2], memory, f"t{self.i}"), total], 2)
        tokens = wide_tokens(total, self.shifted, POOLS[self.o.tokens]) / good.p[..., None].clamp_min(1e-3)
        left, right, areas = sides(w, self.shifted)
        ask = F.pad(ask, (0, 0, left // 2, right // 2)) if left + right else ask
        q = ask.reshape(b * s, r // 2, areas, AREA // 2, c).transpose(1, 2).reshape(b * s * areas, -1, c)
        bias = -F.softplus(self.reach)[:, self.of][:, None] * self.far + self.level[:, self.of][:, None]
        o = self.coarse(q, tokens, good, bias)
        o = o.reshape(b * s, areas, r // 2, AREA // 2, c).transpose(1, 2).reshape(b, s, r // 2, -1, c)
        return o[:, :, :, left // 2:left // 2 + w // 2]

    def look_across_bands(self, ask, tokens, good):
        """Each 2 x 2 pixels ask the band groups of their 8 x 8 cell."""
        b, s, r, w, c = ask.shape
        q = ask.reshape(b, s, r // 4, 4, w // 4, 4, c).transpose(3, 4).reshape(-1, 16, c)
        o = self.spectral(q, tokens, good)
        return o.reshape(b, s, r // 4, w // 4, 4, 4, c).transpose(3, 4).reshape(b, s, r, w, c)

    def forward(self, h, level, tokens, good, memory):
        """good: the reliability of pixels, windows, wide tokens and band groups, the same for all blocks (see QMCAN.reliability)."""
        x = self.r[0](h)
        b, s, r, w, c = x.shape
        ask = x.reshape(b, s, r // 2, 2, w // 2, 2, c).mean((3, 5))
        use = [n for n in ("window", "coarse", "spectral") if n != self.o.without]
        weights = self.mix + (level @ self.mix_level if self.o.conditioned else 0 * level @ self.mix_level)
        weights = torch.softmax(torch.stack([weights[:, ("window", "coarse", "spectral").index(n)] for n in use], -1), -1)
        share = {n: weights[:, i, None, None, None, None] for i, n in enumerate(use)}
        small = []                                                       # two of the three work on 2 x 2 pixels
        if "coarse" in use:
            small.append(share["coarse"] * self.look_wide(x, ask, good["pixels"], good["wide", self.shifted], memory))
        if "spectral" in use:
            small.append(share["spectral"] * self.look_across_bands(ask, tokens, good["bands"]))
        f = twice(sum(small[1:], small[0]))
        if "window" in use:
            f = share["window"] * self.look_near(x, good["windows", self.shifted], memory) + f
        h = h + self.out(self.r[1](f))
        f = self.up(self.r[2](h))
        return h + self.down(self.r[4](torch.relu(conv_rows(self.deep, self.r[3](f), memory, f"d{self.i}"))))


class QMCAN(Base):
    def __init__(self, o):
        super().__init__(o)
        self.token, self.wave = Linear(16, o.channels), nn.Linear(8, o.channels)
        self.blocks = nn.ModuleList(Block(o, i) for i in range(o.blocks))
        self.register_buffer("turns", torch.tensor([1.0, 2.0, 4.0, 8.0]), persistent=False)
        self.register_buffer("cells", torch.tensor([1.0, float(o.ahead == STRIP)])[:, None, None], persistent=False)          # cells of lines that have not come yet do not count

    def reliability(self, good, token_ok, memory):
        """How many good pixels are behind each pixel, window, wide token and band group. This does not depend on the features, so all blocks share it."""
        count = pooled(good)
        count = torch.cat([history(count[:, :, :2], memory, "count"), count], 2)
        result = {"pixels": good, "bands": Good((token_ok * self.cells if self.o.conditioned else (token_ok > 0) * self.cells).flatten(0, 3))}
        for moved in sorted({block.shifted for block in self.blocks}):
            lines = F.pad(torch.cat([previous(good[:, :, :STRIP], 4, memory, "good"), good], 2), (0, 0, 4, 4, 0, 4)) if moved else good
            result["windows", moved] = Good(windows(lines)[..., 0])
            result["wide", moved] = Good(wide_tokens(count, moved, POOLS[self.o.tokens])[..., 0])
        return result

    def body(self, h, good, level, tokens, token_ok, wave, memory):
        """tokens (B, S, 2, W/8, G, 16), token_ok (B, S, 2, W/8, G), wave (B, G) in nm"""
        x = (wave[..., None] - 400) / 2100 * torch.pi * self.turns
        t = self.token(tokens.clamp(-6, 6) / 2) + self.wave(torch.cat([x.sin(), x.cos()], -1).to(h.dtype))[:, None, None, None]
        t, good = t.flatten(0, 3), self.reliability(good, token_ok, memory)
        for block in self.blocks:
            h = block(h, level, t, good, memory)
        return h


def example(o, width=128, strips=1, groups=17, device="cpu"):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g).to(device)
    return (r(1, strips, ROWS, width, 2 * K + 1).abs() * 0.1, torch.full((1, K), 10.0, device=device), r(1, strips, 2, width // 8, groups, 16),
            torch.ones(1, strips, 2, width // 8, groups, device=device), torch.linspace(500, 2300, groups, device=device)[None])


def cost(net, width=1024):
    """Multiply-adds for each new pixel, counted by PyTorch while the network runs once. Look-ahead lines are included."""
    from torch.utils.flop_counter import FlopCounterMode
    device = next(net.parameters()).device
    usual, Attention.fused = Attention.fused, False                      # count the plain version, without the extra channels of the fast one
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as f:
            net(*example(net.o, width, device=device))
    finally:
        Attention.fused = usual
    return f.get_total_flops() / 2 / (STRIP * width)


def build(o):
    """Make a network. A cnn without a given number of layers gets as many as are needed to cost the same as the QMCAN with these options."""
    if o.net == "cnn" and not o.layers:
        from dataclasses import replace
        aim = cost(QMCAN(replace(o, net="qmcan")))
        one = [cost(CNN(replace(o, layers=n))) for n in (1, 2)]
        o = replace(o, layers=max(1, round((aim - one[0]) / (one[1] - one[0])) + 1))
    return (QMCAN if o.net == "qmcan" else CNN)(o)
