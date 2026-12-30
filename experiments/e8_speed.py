"""E8. How fast is the network? Time per strip of 8 lines, one strip after the other as on a satellite, 1000 pixels wide (padded to 1024).

Run it on your computer now for a first impression, and later on the Jetson board, where the numbers count.
The network has to finish a strip in 34.7 ms (PRISMA-type) or, with both instruments together, in 176 ms (HySIS, 22 ms per line).
The times are for 32-bit and 16-bit floating point. INT8 needs an extra step (TensorRT) on the board.
"weights written out" is the attention as it was programmed first: the large matrix of weights goes to memory and back several times.
run   python -m experiments.e8_speed          (nothing else should use the graphics card meanwhile)
"""
import argparse
import numpy as np
import torch
from iirs import report
from iirs.layers import Attention
from iirs.networks import Options, build, cost
from iirs.speed import strip_times

NETS = {"qmcan 64 x 6": Options(), "cnn, same operations": Options(net="cnn"), "cnn 128 x 12 layers": Options(net="cnn", channels=128, layers=12),
        "qmcan 32 x 3": Options(channels=32, blocks=3, heads=2), "cnn, same operations as 32 x 3": Options(net="cnn", channels=32, blocks=3, heads=2)}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--strips", type=int, default=300); a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    report.start("e8_speed")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    print("on", torch.cuda.get_device_name() if dev == "cuda" else "processor")
    rows, out, fast = [], {}, Attention.fused
    for label, o in NETS.items():
        for kind in ("32 bit", "16 bit") if dev == "cuda" else ("32 bit",):
            for written_out in (False, True) if o.net == "qmcan" and fast else (False,):
                net = build(o).to(dev)
                work = 2 * cost(net) * 1000 / 1e9
                Attention.fused = fast and not written_out
                t, kept = strip_times(net, kind == "16 bit", a.strips)
                Attention.fused = fast
                name = label + (", weights written out" if written_out else "")
                p = [float(np.percentile(t, q)) for q in (50, 95, 99, 100)]
                out[f"{name}, {kind}"] = dict(ms=[round(v, 2) for v in p], gop_per_line=round(work, 2), numbers_kept_millions=round(kept / 1e6, 2))
                rows.append([name, kind, f"{work:.2f}"] + [f"{v:.1f}" for v in p] + [f"{8000 / p[2]:.0f}", f"{kept / 1e6:.2f}"])
    print("\n" + report.table(["network", "numbers", "billion operations per line", "ms per strip, median", "95%", "99%", "longest", "lines/s (99%)", "MB kept between strips in INT8"], rows))
    print("\nNeeded: 230 lines/s for PRISMA-type data, 45.5 lines/s for HySIS with two passes (one per instrument), so 91.")
    report.save(f"e8/speed_{dev}.json", dict(device=torch.cuda.get_device_name() if dev == "cuda" else "cpu", runs=out))
