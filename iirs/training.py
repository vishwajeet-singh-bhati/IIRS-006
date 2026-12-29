"""Training loop. It can be stopped at any time (Ctrl+C, power cut) and continues where it was when the same command is run again."""
from dataclasses import dataclass, asdict
import math
import os
import queue
import threading
import time
import numpy as np
import torch
from iirs import report
from iirs.linear import K
from iirs.networks import Options, build, cost, to_strips, cell_strips
from iirs.prepare import open_bank, CELL

RUNS = os.environ.get("IIRS_RUNS", os.path.join(report.ROOT, "runs"))


@dataclass
class Plan:
    steps: int = 30000
    batch: int = 8               # crops per step
    strips: int = 8              # 8 strips = 64 lines, plus 8 look-ahead lines
    width: int = 64
    rate: float = 1e-3
    seed: int = 0
    draws: int = 6               # noise mixtures per training scene


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def precision():
    """Half precision (bfloat16) where the graphics card supports it, otherwise full precision."""
    ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=ok)


def pad_groups(t, n):
    """Sensors have different numbers of band groups; missing ones are filled with zeros and marked as not valid."""
    return np.concatenate([t, np.zeros(t.shape[:2] + (n - t.shape[2],) + t.shape[3:], t.dtype)], 2)


def crop(d, plan, rng, groups):
    """One random piece of a scene, with random flips. The sign of a summary image has no meaning, so it is random as well."""
    lines = (plan.strips + 1) * CELL
    h, w = d["u"].shape[:2]
    r, c = rng.integers(0, (h - lines) // CELL + 1) * CELL, rng.integers(0, (w - plan.width) // CELL + 1) * CELL
    big, small = np.s_[r:r + lines, c:c + plan.width], np.s_[r // CELL:(r + lines) // CELL, c // CELL:(c + plan.width) // CELL]
    sign = rng.choice([-1.0, 1.0], K).astype(np.float32)
    u, lin, aim = d["u"][big] * sign, d["lin"][big] * sign, d["target"][big] * sign
    g = d["wave"].shape[0]
    parts = [np.concatenate([u, lin, d["mask"][big]], -1), lin - aim, pad_groups(d["tokens"][small], groups), pad_groups(d["token_ok"][small], groups)]
    if rng.random() < 0.5: parts = [p[::-1] for p in parts]
    if rng.random() < 0.5: parts = [p[:, ::-1] for p in parts]
    wave = np.concatenate([d["wave"], np.full(groups - g, 1400, np.float32)])
    return parts + [np.array(d["strength"]), wave]


def collate(items, dev):
    raw, error, tokens, ok, strength, wave = (torch.from_numpy(np.ascontiguousarray(np.stack(x))).to(dev, non_blocking=True) for x in zip(*items))
    return (to_strips(raw), strength, cell_strips(tokens), cell_strips(ok), wave), error, raw[..., -1:]


def feed(data, plan, dev, first):
    """A second thread prepares the next batches while the graphics card is busy."""
    groups, box, stop = max(d["wave"].shape[0] for d in data), queue.Queue(6), threading.Event()

    def work():
        step = first
        while not stop.is_set():
            rng = np.random.default_rng([plan.seed, step])               # the crops of a step depend on seed and step only, so a restart changes nothing
            items = [crop(data[rng.integers(len(data))], plan, rng, groups) for _ in range(plan.batch)]
            while not stop.is_set():
                try:
                    box.put(items, timeout=0.5); break
                except queue.Full:
                    pass
            step += 1
    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            yield collate(box.get(), dev)
    finally:
        stop.set()


def loss_of(net, inputs, error, mask):
    """Huber loss in noise units over the new lines. Filled values do not count."""
    guess = net(*inputs)
    error, good = error[:, :guess.shape[1]].clamp(-6, 6), (mask[:, :guess.shape[1]] < 0.5).float()
    e = torch.nn.functional.huber_loss(guess.float(), error, reduction="none")
    return (e * good).sum() / good.sum() / K


@torch.no_grad()
def left_over(net, data, plan, dev, batches=12):
    """Validation: how much of the error of the linear result is left, on fixed crops. 1.0 = the network does nothing useful, 0.0 = perfect."""
    rng, groups = np.random.default_rng(123), max(d["wave"].shape[0] for d in data)
    before = after = 0.0
    net.eval()
    for _ in range(batches):
        inputs, error, _ = collate([crop(data[rng.integers(len(data))], plan, rng, groups) for _ in range(4)], dev)
        with precision():
            guess = net(*inputs).float()
        error = error[:, :guess.shape[1]]
        before += float((error ** 2).sum()); after += float(((error - guess) ** 2).sum())
    net.train()
    return after / before


def name_of(o, plan, extra=""):
    parts, base = [o.net, f"{o.channels}x{o.blocks}", f"{plan.steps}steps"], Options()
    parts += [f"batch{plan.batch}"] if plan.batch != Plan().batch else []
    parts += [f"{k}-{getattr(o, k)}" for k in ("kind", "tokens", "ahead", "conditioned", "without") if getattr(o, k) != getattr(base, k)]
    return "_".join(parts + ([extra] if extra else []) + [f"seed{plan.seed}"])


def train(o, plan, folders, val_folders, name, start_from=None):
    """Train one network, or load it if it is finished. Returns the network."""
    dev, folder = device(), os.path.join(RUNS, name)
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(plan.seed)
    torch.backends.cudnn.benchmark = True                                # lets the graphics card pick its fastest convolution
    final, last = os.path.join(folder, "final.pt"), os.path.join(folder, "last.pt")
    if os.path.exists(final):
        print(f"{name}: already trained", flush=True)
        return load(name)
    net = build(o).to(dev)
    weights = sum(p.numel() for p in net.parameters())
    print(f"{name}: {weights / 1e3:.0f}k weights, {cost(net) / 1e3:.0f}k multiply-adds per pixel, {len(folders)} training scenes x noise mixtures, on {dev}", flush=True)
    if start_from:
        net.load_state_dict(torch.load(os.path.join(RUNS, start_from, "final.pt"), map_location=dev, weights_only=True)["net"])
    opt = torch.optim.AdamW(net.parameters(), lr=plan.rate, weight_decay=1e-4)
    warm = min(500, plan.steps // 10 + 1)
    rate = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, plan.steps - warm))))
    step, history = 0, []
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=True)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); rate.load_state_dict(s["rate"]); step, history = s["step"], s["history"]
        print(f"  continues at step {step}", flush=True)
    data, val = [open_bank(f) for f in folders], [open_bank(f) for f in val_folders]
    every, t0, first, losses = max(1, plan.steps // 15), time.time(), step, []
    batches = feed(data, plan, dev, step)
    try:
        while step < plan.steps:
            inputs, error, mask = next(batches)
            with precision():
                loss = loss_of(net, inputs, error, mask)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); rate.step(); step += 1; losses.append(loss.detach())
            if step % every == 0 or step == plan.steps:
                mean = torch.stack(losses).mean().item(); losses = []
                if not math.isfinite(mean):
                    raise RuntimeError("The loss is not a number any more. Please push the log.")
                v = left_over(net, val, plan, dev) if val else float("nan")
                speed = (time.time() - t0) / (step - first)
                history.append([step, round(mean, 4), round(v, 4)])
                print(f"  step {step:6d}  loss {mean:.4f}  error left on validation {v:.3f}  {1000 * speed:.0f} ms per step, {speed * (plan.steps - step) / 60:.0f} min to go", flush=True)
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rate=rate.state_dict(), step=step, history=history), last + ".tmp")
                os.replace(last + ".tmp", last)
    finally:
        batches.close()
    torch.save(dict(net=net.state_dict(), options=asdict(net.o), plan=asdict(plan), history=history), final + ".tmp")
    os.replace(final + ".tmp", final)
    if os.path.exists(last):
        os.remove(last)
    if dev == "cuda":
        print(f"  largest memory use {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    return net


def load(name):
    s = torch.load(os.path.join(RUNS, name, "final.pt"), map_location=device(), weights_only=True)
    net = build(Options(**s["options"])).to(device())
    net.load_state_dict(s["net"])
    net.history = s["history"]
    return net
