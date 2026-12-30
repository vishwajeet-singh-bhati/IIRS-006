"""Run a trained network over a whole scene, strip after strip, and score the result."""
import numpy as np
import torch
from iirs import metrics
from iirs.layers import STRIP, set_mode
from iirs.networks import to_strips, cell_strips
from iirs.prepare import open_bank, test_case
from iirs.training import Plan, collate, crop, device
from iirs.trust import trusted


@torch.no_grad()
def run_scene(net, d, strips=16):
    """The error that the network finds in the 12 summary images of the linear result, for all lines of a scene."""
    dev, memory, out = next(net.parameters()).device, {}, []
    net.eval()
    end = lambda t, n: np.concatenate([t, np.repeat(t[-1:], n, 0)])       # at the end of a scene the last line is repeated as look-ahead
    raw = end(np.concatenate([d["u"], d["lin"], d["mask"]], -1), STRIP)
    tokens, ok = end(d["tokens"], 1), end(d["token_ok"], 1)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None].to(dev)
    strength, wave = f(np.array(d["strength"])), f(np.array(d["wave"]))
    total = d["u"].shape[0] // STRIP
    for i in range(0, total, strips):
        n = min(i + strips, total)
        out.append(net(to_strips(f(raw[i * STRIP:(n + 1) * STRIP])), strength, cell_strips(f(tokens[i:n + 1])), cell_strips(f(ok[i:n + 1])), wave, memory)[0].float().cpu().numpy())
    return np.concatenate(out)


def bands(d, error=None):
    """All bands in the units of the scene: the linear result, corrected by what the network found."""
    f = d["full"]
    x = f["x"] if error is None else f["x"] - error @ f["basis"].T
    return x * f["sigma"] + f["mean"]


@torch.no_grad()
def calibrate(net, folders, crops=48):
    """INT8 after training: watch the largest value at every place on training crops with all kinds of noise."""
    plan, rng, data = Plan(), np.random.default_rng(5), [open_bank(f) for f in folders]
    groups = max(d["wave"].shape[0] for d in data)
    net.eval(); set_mode(net, "watch")
    for i in range(0, crops, 4):
        inputs, *_ = collate([crop(data[(i + j) * 7 % len(data)], plan, rng, groups) for j in range(4)], device())
        net(*inputs)
    set_mode(net, "off")


def score(net, scene, condition, seed=7, int8=True, columns=True, strict=True):
    """Scores of one scene with one kind of noise: noisy, linear stage, network, network in INT8, and the last two with the trust factors."""
    d = test_case(scene, condition, seed, columns, strict)
    f, result = d["full"], {}
    result["noisy"], result["linear"] = metrics.scores(f["noisy"], f["clean"]), metrics.scores(bands(d), f["clean"])
    wrong = d["lin"] - d["target"]
    result["perfect"] = metrics.scores(bands(d, wrong), f["clean"])       # what a network without any mistake would reach
    for mode in ("off", "int8") if int8 else ("off",):
        set_mode(net, mode)
        e, name = run_scene(net, d), "network" if mode == "off" else "int8"
        safe, a = trusted(d, lambda x: run_scene(net, x), e)
        result[name], result[name + "_trusted"] = metrics.scores(bands(d, e), f["clean"]), metrics.scores(bands(d, safe), f["clean"])
        if mode == "off":
            result["error_left"] = round(float(((wrong - e) ** 2).mean() / (wrong ** 2).mean()), 4)
            result["factors"] = [round(float(v), 3) for v in a[-1]]
    set_mode(net, "off")
    return result
