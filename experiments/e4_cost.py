"""E4, second part. What does a plain convolutional network reach with the same TIME instead of the same number of operations?

On a graphics card a convolution is much faster than attention for the same number of operations. So a reviewer may ask what a larger CNN would do in the time of
QMCAN. Here networks of several sizes are trained in the same way (12000 steps, same crops), timed strip by strip and tested on the unseen scenes.
The table then compares QMCAN with a CNN of equal operations and with a CNN of equal time (read off between the sizes that were trained).

run   python -m experiments.e4_cost          (7 new networks; the two smallest come from E4 small; nothing else should use the graphics card)
      python -m experiments.e4_cost --seeds 0 1 2
"""
from dataclasses import replace
import numpy as np
from experiments.e4_attention import arguments, run, setup
from iirs import report
from iirs.networks import Options, build, cost
from iirs.speed import strip_times
from iirs.training import device

SIZES = {"qmcan 32 x 3": Options(channels=32, blocks=3, heads=2), "qmcan 48 x 4": Options(channels=48, blocks=4, heads=4), "qmcan 64 x 6": Options(),
         "cnn 32 x 7 layers": Options(net="cnn", channels=32, blocks=3, heads=2), "cnn 48 x 9 layers": Options(net="cnn", channels=48, layers=9),
         "cnn 64 x 11 layers": Options(net="cnn", channels=64, layers=11), "cnn 96 x 12 layers": Options(net="cnn", channels=96, layers=12),
         "cnn 128 x 12 layers": Options(net="cnn", channels=128, layers=12), "cnn 192 x 12 layers": Options(net="cnn", channels=192, layers=12)}


def read_off(x, points):
    """Value of a curve at x, between its points on a logarithmic scale. Outside of the points: nan."""
    points = sorted(points)
    xs, ys = np.log([p[0] for p in points]), [p[1] for p in points]
    return float(np.interp(np.log(x), xs, ys, left=np.nan, right=np.nan))


if __name__ == "__main__":
    a = arguments(); a.set_defaults(preset="small", seeds=[0]); a.add_argument("--only", nargs="*", help="for example  --only \"cnn 96 x 12 layers\"")
    a = a.parse_args()
    report.start("e4_cost")
    base, plan, train_scenes, val_scenes, test_scenes = setup(a)
    sizes = {k: v for k, v in SIZES.items() if not a.only or k in a.only}
    print("Timing all networks first (1024 pixels wide, 16 bit on a graphics card)", flush=True)
    speed = {}
    for label, o in sizes.items():
        net = build(o).to(device())
        speed[label] = cost(net) / 1e3, float(np.median(strip_times(net, half=device() == "cuda", strips=200 if device() == "cuda" else 5)[0]))
        print(f"  {label:20s}{speed[label][0]:6.0f}k multiply-adds per pixel, {speed[label][1]:6.2f} ms per strip", flush=True)
    slowest, larger = max([v[1] for k, v in speed.items() if k.startswith("qmcan")], default=np.inf), []
    for k in sorted([k for k in sizes if k.startswith("cnn")], key=lambda k: speed[k][1]):
        if larger:                                                       # one CNN that is slower than every QMCAN is enough to read off the value between
            print(f"  {k}: slower than needed, left out"); sizes.pop(k)
        elif speed[k][1] > slowest:
            larger.append(k)
    rows, gains, out = [], {}, {}
    for label, o in sizes.items():
        folder = "e4" if o.channels == 32 and a.preset == "small" else "cost" if a.preset != "smoke" else "smoke_cost"
        rs = [run(o, replace(plan, seed=s), folder, train_scenes, val_scenes, test_scenes) for s in a.seeds]
        g = {c: [r["scores"][c]["network_trusted"]["psnr"] - r["scores"][c]["linear"]["psnr"] for r in rs] for c in rs[0]["scores"]}
        gains[label] = float(np.mean(list(g.values())))
        kinds = list(dict.fromkeys(c.split()[1] for c in g))
        rows.append([label, f"{speed[label][0]:.0f}k", f"{speed[label][1]:.2f}", f"{gains[label]:+.3f}"] + [f"{np.mean([v for c, v in g.items() if c.endswith(k)]):+.2f}" for k in kinds])
        out[label] = dict(kmacs=round(speed[label][0], 1), ms=round(speed[label][1], 3), gain=round(gains[label], 4), cases={c: [round(x, 3) for x in v] for c, v in g.items()})
    print("\nGain over the linear stage in dB, with trust factors, mean over the unseen scenes\n")
    print(report.table(["network", "multiply-adds per pixel", "ms per strip", "all"] + kinds, rows))
    cnn = [(speed[k][0], speed[k][1], gains[k]) for k in sizes if k.startswith("cnn")]
    if len(cnn) > 1:
        rows = []
        for k in [k for k in sizes if k.startswith("qmcan")]:
            same_work, same_time = read_off(speed[k][0], [(c[0], c[2]) for c in cnn]), read_off(speed[k][1], [(c[1], c[2]) for c in cnn])
            rows.append([k, f"{gains[k]:+.3f}", f"{same_work:+.3f}", f"{same_time:+.3f}", f"{gains[k] - same_work:+.3f}", f"{gains[k] - same_time:+.3f}"])
            out[k].update(cnn_same_operations=round(same_work, 4), cnn_same_time=round(same_time, 4))
        print("\n" + report.table(["network", "its gain", "CNN with the same operations", "CNN with the same time", "lead at the same operations", "lead at the same time"], rows))
        print("\nnan: no CNN of that size was trained. All times are from this computer; the Jetson board may give another picture.")
    if a.preset != "smoke":
        report.save("cost/table.json", out)
