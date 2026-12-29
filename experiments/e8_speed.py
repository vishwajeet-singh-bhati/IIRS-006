"""E8. How fast is the network? Time per strip of 8 lines, one strip after the other as on a satellite, 1000 pixels wide (padded to 1024).

Run it on your computer now for a first impression, and later on the Jetson board, where the numbers count.
The network has to finish a strip in 34.7 ms (PRISMA-type) or, with both instruments together, in 176 ms (HySIS, 22 ms per line).
The times are for 32-bit and 16-bit floating point. INT8 needs an extra step (TensorRT) on the board.
run   python -m experiments.e8_speed
"""
import argparse
import time
import numpy as np
import torch
from iirs import report
from iirs.networks import Options, build, cost, example

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--strips", type=int, default=300); a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    report.start("e8_speed")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    print("on", torch.cuda.get_device_name() if dev == "cuda" else "processor")
    rows, out = [], {}
    for label, o in {"qmcan 64 x 6": Options(), "cnn, same cost": Options(net="cnn"), "qmcan 32 x 3": Options(channels=32, blocks=3, heads=2)}.items():
        for kind in ("32 bit", "16 bit") if dev == "cuda" else ("32 bit",):
            net = build(o).to(dev).eval()
            work = 2 * cost(net) * 1000 / 1e9
            x = example(net.o, width=1024, groups=5, device=dev)          # 66 bands = 5 groups
            if kind == "16 bit":
                net, x = net.half(), tuple(t.half() for t in x)
            memory, times = {}, []
            with torch.no_grad():
                for i in range(a.strips + 30):
                    if dev == "cuda": torch.cuda.synchronize()
                    t = time.perf_counter()
                    net(*x, memory)
                    if dev == "cuda": torch.cuda.synchronize()
                    times.append(1000 * (time.perf_counter() - t))
            t = np.array(times[30:])                                      # the first strips are slower, they are left out
            kept = sum(v.numel() for v in memory.values()) / 1e6
            out[f"{label}, {kind}"] = dict(ms=[round(float(np.percentile(t, p)), 2) for p in (50, 95, 99, 100)], gop_per_line=round(work, 2), numbers_kept_millions=round(kept, 2))
            rows.append([label, kind, f"{work:.2f}"] + [f"{np.percentile(t, p):.1f}" for p in (50, 95, 99, 100)] + [f"{8000 / np.percentile(t, 99):.0f}", f"{kept:.2f}"])
    print("\n" + report.table(["network", "numbers", "billion operations per line", "ms per strip, median", "95%", "99%", "longest", "lines/s (99%)", "MB kept between strips in INT8"], rows))
    print("\nNeeded: 230 lines/s for PRISMA-type data, 45.5 lines/s for HySIS with two passes (one per instrument), so 91.")
    report.save(f"e8/speed_{dev}.json", dict(device=torch.cuda.get_device_name() if dev == "cuda" else "cpu", runs=out))
