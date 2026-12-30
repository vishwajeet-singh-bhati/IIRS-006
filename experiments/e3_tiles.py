"""E3. Can the satellite judge its own tiles without a clean image? About 10 minutes, no graphics card needed.

Part 1  Quality score: the better one of two tiles should get the higher score in at least 90% of all pairs.
Part 2  Damage check: tiles are damaged on purpose. At least 95% of them should be noticed, with at most 5% false alarms on healthy tiles.
        A tile counts as damaged if its true error is at least 25% larger than after the linear stage.
        Two ways to set the alarm: fixed (learned on other scenes) and relative (compared with the other tiles of the same scene, with a fixed upper limit).
Part 2 needs a trained network. Without --net the newest finished QMCAN of E4 is used.
"""
import argparse
import glob
import os
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
from iirs import report, scenes
from iirs.evaluate import bands, run_scene
from iirs.layers import Conv, Linear
from iirs.prepare import test_case
from iirs.tiles import TILE, distance, expected_error, quality, share_in_order, tiles_of, true_quality


def flip_bits(net, count, rng):
    """Radiation: flip random bits in the INT8 weights. Returns a function that repairs the network."""
    layers = [m for m in net.modules() if isinstance(m, (Linear, Conv))]
    saved, size = [m.weight.data.clone() for m in layers], np.array([m.weight.numel() for m in layers])
    for i in rng.choice(len(layers), count, p=size / size.sum()):
        w = layers[i].weight.data.view(-1)
        j, step = int(rng.integers(w.numel())), float(w.abs().max()) / 127
        q = np.uint8(np.int8(np.clip(round(float(w[j]) / step), -127, 127))) ^ np.uint8(1 << rng.integers(8))
        w[j] = float(np.int8(q)) * step

    def repair():
        for m, w in zip(layers, saved):
            m.weight.data.copy_(w)
    return repair


def damaged(net, d, rng):
    """The healthy result and damaged versions of it, all in noise units."""
    f = d["full"]
    b = f["x"].shape[-1]
    fix = lambda: f["x"] - run_scene(net, d) @ f["basis"].T
    x = fix()
    yield "healthy", x
    for s in (0.5, 0.7, 1.0):
        yield f"blur, {s} pixel", gaussian_filter(x, (s, s, 0))
    for n in (3, 5):
        yield f"smoothing over {n} bands", uniform_filter1d(x, n, axis=-1)
    i = np.clip(np.arange(b) + 0.5, 0, b - 1); lo = np.floor(i).astype(int); t = (i - lo).astype(np.float32)
    yield "spectrum moved by half a band", x[..., lo] * (1 - t) + x[..., np.minimum(lo + 1, b - 1)] * t
    g = x.copy(); a = rng.integers(0, max(1, b - 16)); g[..., a:a + 16] *= 1.2
    yield "one band group 20% too bright", g
    for n in (3, 30, 300):
        repair = flip_bits(net, n, rng)
        yield f"{n} flipped bits", fix()
        repair()


def newest():
    from iirs.training import RUNS
    found = sorted(glob.glob(os.path.join(RUNS, "*", "final.pt")), key=os.path.getmtime)
    others = ("cnn", "_16x2_", "kind-", "tokens-", "ahead-", "conditioned-", "without-", "copies", "adapted")      # quick test, E6 and E7
    good = [f for f in found if not any(w in f for w in others)] or found
    return os.path.basename(os.path.dirname(good[-1])) if good else ""


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--net", default=""); a.add_argument("--scenes", nargs="*")
    a = a.parse_args()
    report.start("e3_tiles")
    names = a.scenes or [n for n in scenes.FIRST_FOUR + ["botswana", "nefeli", "ksc", "dc_mall"] if n in scenes.available()]
    out = {}

    print("Part 1. Quality score on the linear result")
    pool, rows = [], []
    for name in names:
        inside, together = [], []
        for condition in ("normal", "dark", "mixed"):
            d = test_case(name, condition); f = d["full"]
            x, error = bands(d), expected_error(f["basis"], f["cov"], f["sigma"].astype(np.float64))
            pairs = list(zip([true_quality(x[t], f["clean"][t]) for t in tiles_of(x.shape[:2])], quality(f, x, error)))
            inside.append(share_in_order(*zip(*pairs))); together += pairs
        pool += together
        rows.append([name] + [f"{100 * v:.0f}%" for v in inside] + [f"{100 * share_in_order(*zip(*together)):.0f}%"])
        out[name] = [round(v, 4) for v in inside] + [round(share_in_order(*zip(*together)), 4)]
    out["mean"], out["all"] = round(float(np.nanmean([out[n][:3] for n in names])), 4), round(share_in_order(*zip(*pool)), 4)
    print(report.table(["scene", "tiles of one scene, normal light", "dark", "mixed", "all three together"], rows))
    print(f"pairs in the right order: {100 * out['mean']:.1f}% within one scene (goal: 90%), {100 * out['all']:.1f}% over all scenes and noise levels together\n", flush=True)

    from iirs.training import load
    name = a.net or newest()
    if not name:
        print("Part 2 needs a trained network. Run E4 first."); report.save("e3/tiles.json", dict(ranking=out)); raise SystemExit
    net = load(name)
    print("Part 2. Damage check with the network", name)
    data = {}
    for scene in names:
        for condition in ("normal", "dark"):
            d, rng = test_case(scene, condition, seed=21), np.random.default_rng(5)
            f = d["full"]
            z, true, x0 = (f["y"] - f["mean"]) / f["sigma"], (f["clean"] - f["mean"]) / f["sigma"], f["x"]
            for kind, x in damaged(net, d, rng):
                for t in tiles_of(z.shape[:2]):
                    worse = ((x[t] - true[t]) ** 2).mean() / ((x0[t] - true[t]) ** 2).mean()
                    data.setdefault((scene, condition, kind), []).append(np.r_[worse, distance(z[t] - x[t], z[t] - x0[t])])
        print(" ", scene, "done", flush=True)
    data = {k: np.array(v) for k, v in data.items()}
    kinds = list(dict.fromkeys(k[2] for k in data))
    healthy = {s: np.concatenate([data[(s, c, "healthy")] for c in ("normal", "dark")]) for s in names}
    curve, rows = [], []
    for share in (0.90, 0.95, 0.98, 0.99, 0.995):                          # how many healthy tiles of the OTHER scenes may pass
        for way in ("fixed", "relative"):
            hit = np.zeros(4)                                              # damaged, noticed, healthy, false alarms
            detail, per_scene = {}, {}
            for scene in names:
                others = np.concatenate([healthy[s] for s in names if s != scene])[:, 1:]
                scale = np.quantile(others, 0.95, 0)
                level = np.quantile((others / scale).max(1), share)
                own = np.median(healthy[scene][:, 1:], 0)                  # on board: the tiles before this one
                typical = np.median(others, 0)
                for (s, c, kind), r in data.items():
                    if s != scene:
                        continue
                    v = (r[:, 1:] / scale).max(1)
                    if way == "relative":
                        v = np.maximum((r[:, 1:] / (scale * np.clip(own / typical, 0.5, 3))).max(1), v / 3)
                    alarm, bad = v > level, r[:, 0] > 1.25
                    hit += [bad.sum(), (alarm & bad).sum(), (~bad).sum() if kind == "healthy" else 0, (alarm & ~bad).sum() if kind == "healthy" else 0]
                    n = detail.setdefault(kind, np.zeros(2)); n += [bad.sum(), (alarm & bad).sum()]
                    if kind == "healthy":
                        n = per_scene.setdefault(scene, np.zeros(2)); n += [(~bad).sum(), (alarm & ~bad).sum()]
            rows.append([way, f"{100 * share:.1f}%", f"{100 * hit[1] / max(hit[0], 1):.2f}%", f"{100 * hit[3] / max(hit[2], 1):.1f}%"])
            curve.append(dict(way=way, share=share, noticed=hit[1] / max(hit[0], 1), false_alarms=hit[3] / max(hit[2], 1), damaged=int(hit[0]), healthy=int(hit[2]), kinds={k: v.tolist() for k, v in detail.items()}, scenes={k: v.tolist() for k, v in per_scene.items()}))
    print(report.table(["alarm level", "healthy tiles of other scenes that pass", "damaged tiles noticed", "false alarms"], rows))
    print(f"\n{curve[0]['damaged']} damaged and {curve[0]['healthy']} healthy tiles of {TILE} x {TILE} pixels. Goal: at least 95% noticed, at most 5% false alarms.\n")
    print("Noticed by kind of damage (relative, 98%)")
    for k in kinds[1:]:
        n, seen = curve[5]["kinds"][k]
        print(f"  {k:32s}" + (f"{seen:.0f} of {n:.0f}" if n else "never made a tile 25% worse than the linear stage"))
    print("False alarms by scene (relative, 98%)")
    for k, (n, wrong) in curve[5]["scenes"].items():
        print(f"  {k:32s}{wrong:.0f} of {n:.0f}" + ("" if scenes.SCENES[k]["role"] == "train" else "   (the network has never seen this scene)"))
    report.save("e3/tiles.json", dict(ranking=out, network=name, check=curve))
