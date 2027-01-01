"""E8. How fast is the network? Time per strip of 8 lines, one strip after the other as on a satellite, 1000 pixels wide (padded to 1024).

Run it on your computer now for a first impression, and later on the Jetson board, where the numbers count.
The network has to finish a strip in 34.7 ms (PRISMA-type) or, with both instruments together, in 176 ms (HySIS, 22 ms per line).
The table has two times, see iirs/speed.py: every small job started from Python, and all jobs of a strip recorded once and repeated by the card itself.
INT8 needs an extra step (TensorRT) on the board.
run   python -m experiments.e8_speed          (nothing else should use the graphics card meanwhile)
"""
import argparse
import numpy as np
import torch
from iirs import report
from iirs.networks import Options, build, cost
from iirs.speed import strip_times

NETS = {"qmcan 64 x 6": Options(), "cnn, same operations": Options(net="cnn"), "cnn 128 x 12 layers": Options(net="cnn", channels=128, layers=12),
        "cnn 192 x 12 layers": Options(net="cnn", channels=192, layers=12),
        "qmcan 32 x 3": Options(channels=32, blocks=3, heads=2), "cnn, same operations as 32 x 3": Options(net="cnn", channels=32, blocks=3, heads=2)}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--strips", type=int, default=300); a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    report.start("e8_speed")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    print("on", torch.cuda.get_device_name() if dev == "cuda" else "processor")
    rows, out = [], {}
    percent = lambda t, q: float(np.percentile(t, q))
    for label, o in NETS.items():
        for kind in ("32 bit", "16 bit") if dev == "cuda" else ("32 bit",):
            net = build(o).to(dev)
            work = 2 * cost(net) * 1000 / 1e9
            r = strip_times(net, kind == "16 bit", a.strips)
            row = [label, kind, f"{work:.2f}", r["jobs"], f"{r['kept'] / 1e6:.2f}", f"{percent(r['ms'], 50):.1f} / {percent(r['ms'], 99):.1f}"]
            one = dict(gop_per_line=round(work, 2), jobs=r["jobs"], numbers_kept_millions=round(r["kept"] / 1e6, 2), started_ms=[round(percent(r["ms"], q), 2) for q in (50, 95, 99, 100)])
            best = r["ms"]
            if dev == "cuda":
                try:
                    q = strip_times(net, False, a.strips, recorded=True) if kind == "32 bit" else strip_times(net, True, a.strips, recorded=True)
                    best = q["ms"]
                    one.update(recorded_ms=[round(percent(best, p), 2) for p in (50, 95, 99, 100)], difference=q["difference"])
                    row.append(f"{percent(best, 50):.1f} / {percent(best, 99):.1f}")
                    if not q["difference"] < (0.05 if kind == "16 bit" else 1e-3):
                        print(f"  {label}, {kind}: the recording gives other results (difference {q['difference']:.1e}), do not use its time", flush=True)
                except RuntimeError as e:
                    print(f"  {label}, {kind}: recording does not work here: {str(e).splitlines()[0]}", flush=True)
                    row.append("-")
            else:
                row.append("-")
            rows.append(row + [f"{8000 / percent(best, 99):.0f}"])
            out[f"{label}, {kind}"] = one
            print(f"  {label}, {kind}: done", flush=True)
    print("\n" + report.table(["network", "numbers", "billion operations per line", "jobs per strip", "MB kept in INT8", "ms per strip, started: median / 99%", "ms per strip, recorded: median / 99%", "lines/s (99%)"], rows))
    print("\nNeeded: 230 lines/s for PRISMA-type data, 45.5 lines/s for HySIS with two passes (one per instrument), so 91.")
    report.save(f"e8/speed_{dev}.json", dict(device=torch.cuda.get_device_name() if dev == "cuda" else "cpu", runs=out))
