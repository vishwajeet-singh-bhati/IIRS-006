"""What can this computer do? Takes 1 to 5 minutes.

Looks at Python, packages, memory, disk and graphics card, then times real training steps of the two networks of E4.
Nothing is installed or changed. The summary is saved in results/pc.json.

run   python -m tools.check_pc
"""
import importlib.metadata as packages
import os
import platform
import shutil
import subprocess
import sys
import time
from iirs import report

INSTALL = "pip install torch --index-url https://download.pytorch.org/whl/cu132"
NEEDED = ["torch", "numpy", "scipy", "numba", "scikit-learn", "tifffile", "imagecodecs", "h5py", "psutil"]


def nvidia():
    """Name, driver and memory of the first graphics card, as the NVIDIA driver reports them."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = line.strip().splitlines()
    return [x.strip() for x in line[0].split(",")] if line and "," in line[0] else None


def training_step(o, batch, strips=8, steps=12):
    """Time and memory of one training step with invented data of the right size. Returns (seconds, GB) or None if the memory is not enough."""
    import torch
    from iirs.networks import build, example
    from iirs.training import device, precision
    dev = device()
    gpu = dev == "cuda"
    if gpu:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        net = build(o).to(dev)
        opt = torch.optim.AdamW(net.parameters())
        x = tuple(t.repeat_interleave(batch, 0) for t in example(o, width=64, strips=strips, device=dev))
        times = []
        for _ in range(steps):
            t = time.perf_counter()
            with precision():
                loss = net(*x).float().square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if gpu:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        memory = torch.cuda.max_memory_reserved() / 1e9 if gpu else 0.0
        return sorted(times[2:])[len(times[2:]) // 2], memory
    except torch.OutOfMemoryError:
        return None


def show(name, value):
    print(f"{name:18s}{value}", flush=True)


if __name__ == "__main__":
    report.start("check_pc")
    advice, out = [], {}

    out["system"] = f"{platform.system()} {platform.release()} ({platform.version()}), {platform.machine()}"
    out["python"] = platform.python_version()
    out["processor"] = f"{platform.processor()}, {os.cpu_count()} threads"
    out["disk_free_gb"] = round(shutil.disk_usage(report.ROOT).free / 1e9)
    show("system", out["system"]); show("python", out["python"]); show("processor", out["processor"])
    if not (3, 11) <= sys.version_info[:2] <= (3, 14) or sys.maxsize < 2 ** 32:
        advice.append("Python has to be a 64-bit version from 3.11 to 3.14. Install 3.13 from python.org and make the .venv again with: py -3.13 -m venv .venv")
    if sys.prefix == sys.base_prefix:
        advice.append("The virtual environment is not active. Run: .\\.venv\\Scripts\\Activate.ps1")
    versions = {}
    for p in NEEDED:
        try:
            versions[p] = packages.version(p)
        except packages.PackageNotFoundError:
            versions[p] = "missing"
    out["packages"] = versions
    show("packages", ", ".join(f"{k} {v}" for k, v in versions.items()))
    if any(v == "missing" for k, v in versions.items() if k != "torch"):
        advice.append("Packages are missing. Run: pip install -r requirements.txt")
    if versions["psutil"] != "missing":
        import psutil
        m = psutil.virtual_memory()
        out["memory_gb"] = [round(m.total / 1e9, 1), round(m.available / 1e9, 1)]
        show("memory", f"{out['memory_gb'][0]} GB, {out['memory_gb'][1]} GB of it free")
        if m.total < 12e9:
            advice.append("With less than 12 GB of memory, close the browser before E1 to E4.")
    show("disk", f"{out['disk_free_gb']} GB free")
    if out["disk_free_gb"] < 10:
        advice.append("The scenes and the prepared training data need about 6 GB. Please make room for at least 10 GB.")

    card = nvidia()
    out["card"] = card
    show("graphics card", ", ".join(["", "driver ", "memory ", "in use "][i] + v for i, v in enumerate(card)) if card else "no NVIDIA card found")
    if versions["torch"] == "missing":
        advice.append("PyTorch is missing. Run: " + INSTALL)
    else:
        import torch
        ready = torch.cuda.is_available()
        out["torch"] = dict(version=torch.__version__, cuda=torch.version.cuda, ready=ready)
        show("pytorch", f"{torch.__version__}, " + ("can use the graphics card" if ready else "uses the processor only"))
        if not ready and card and torch.version.cuda is None:
            advice.append("There is a graphics card, but this PyTorch is the version without graphics support. Run: pip uninstall -y torch   and then: " + INSTALL)
        elif not ready and card:
            advice.append("PyTorch cannot use the graphics card, most likely because its driver is too old. Install the newest driver from nvidia.com (580 or newer), restart, and run this check again. Cards before the RTX 20 and GTX 16 series need another version of PyTorch; say so in the chat.")
        elif not ready:
            advice.append("Without an NVIDIA card E0 to E3 work as planned, and E4 small runs overnight (see the time above). E4 full needs a card: say so in the chat, then we move it to Kaggle or a computer of the institute.")

    if versions["torch"] != "missing" and "missing" not in versions.values():
        from iirs.networks import Options
        from iirs.training import precision
        small, full = dict(channels=32, blocks=3, heads=2), {}
        if out["torch"]["ready"]:
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            out["half_precision"] = precision()._enabled
            show("half precision", "yes" if out["half_precision"] else "no, the card is too old for it, so the training is slower")
            print("\nTiming real training steps ...", flush=True)
            out["steps"] = {}
            for size, o in (("small", small), ("full", full)):
                for batch in (8, 4, 2):
                    r = [training_step(Options(net=n, **o), batch) for n in ("qmcan", "cnn")]
                    if None in r or max(x[1] for x in r) > 0.92 * total:  # Windows would move data to normal memory without a word, which is very slow
                        print(f"  {size}, {batch} crops per step: does not fit into {total:.1f} GB", flush=True)
                        continue
                    steps = 12000 if size == "small" else 30000
                    hours = [x[0] * steps / 3600 for x in r]
                    qmcan, cnn, memory = 1000 * r[0][0], 1000 * r[1][0], max(x[1] for x in r)
                    out["steps"][size] = dict(batch=batch, qmcan_ms=round(qmcan), cnn_ms=round(cnn), memory_gb=round(memory, 1), hours_for_three_runs=round(3 * sum(hours), 1))
                    print(f"  {size}, {batch} crops per step: QMCAN {qmcan:.0f} ms, CNN {cnn:.0f} ms, {memory:.1f} GB."
                          f"  E4 {size} with three seeds: about {3 * sum(hours):.1f} hours", flush=True)
                    if batch != 8:
                        advice.append(f"Use --batch {batch} for every E4, E6 and E7 command with --preset {size}. The comparison is only fair if all networks use the same number.")
                    break
                else:
                    advice.append(f"The {size} network does not fit on this card. Post this output in the chat, then we make a version that needs less memory.")
        else:
            print("\nTiming a training step of the small network on the processor ...", flush=True)
            r = training_step(Options(**small), 2, steps=4)
            out["steps"] = dict(processor_small_ms=round(1000 * r[0]))
            print(f"  QMCAN small, 2 crops per step: {1000 * r[0]:.0f} ms, so one network of E4 small would take about {r[0] * 4 * 12000 / 3600:.1f} hours", flush=True)

    print("\n" + ("To do\n" + "\n".join("  * " + a for a in advice) if advice else "Everything is ready."))
    out["advice"] = advice
    report.save("pc.json", out)
