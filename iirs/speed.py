"""Time of a network, strip after strip, as it would run on a satellite.

On a graphics card there are two ways to run it:
started    Python starts every small job (a matrix product, a sum, a copy) one after the other. QMCAN has about 700 of them for each strip, the CNN about 100,
           and every start takes time of its own. With so many small jobs the card mostly waits for the next one.
recorded   the card records all jobs of one strip once and then repeats them by itself (CUDA graph). Nothing waits for Python. This is closer to a satellite,
           where the network is compiled.
"""
import time
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from iirs.networks import example

NO_WORK = {"view", "reshape", "_unsafe_view", "permute", "transpose", "t", "expand", "unsqueeze", "squeeze", "slice", "select", "split", "split_with_sizes", "unbind",
           "detach", "alias", "chunk", "unfold", "as_strided", "_reshape_alias", "_fused_sdp_choice"}


class Jobs(TorchDispatchMode):
    """Counts the jobs of the card. Operations that only look at the same memory in another way are free."""
    count = 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        self.count += f.overloadpacket.__name__ not in NO_WORK
        return f(*args, **(kwargs or {}))


def record(net, x, memory):
    """Returns a function that runs one strip from the recording, and the largest difference to the normal way after two strips."""
    kept = {k: v.clone() for k, v in memory.items()}
    for _ in range(2):
        expected = net(*x, memory)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        now = dict(kept)
        result = net(*x, now)
        for k in kept:                                                   # what the next strip needs stays in the same place
            kept[k].copy_(now[k])
    graph.replay(); graph.replay()
    torch.cuda.synchronize()
    return graph.replay, float((result - expected).abs().max())


@torch.no_grad()
def strip_times(net, half=False, strips=300, width=1024, groups=5, recorded=False):
    """Times of single strips of 8 lines. 5 band groups = 66 bands.
    Returns a dict: ms (one time for each strip), kept (numbers that stay from strip to strip), jobs, difference (only recorded)."""
    dev = next(net.parameters()).device
    net = net.eval()
    x = example(net.o, width=width, groups=groups, device=dev)
    if half:
        net, x = net.half(), tuple(t.half() for t in x)
    wait = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
    memory, out = {}, {}
    for _ in range(3):
        net(*x, memory)
    with Jobs() as jobs:
        net(*x, memory)
    out.update(jobs=jobs.count, kept=sum(v.numel() for v in memory.values()))
    run = lambda: net(*x, memory)
    if recorded:
        run, out["difference"] = record(net, x, memory)
    times = []
    for _ in range(strips + 30):                                         # the first 30 are slower and are left out
        wait(); t = time.perf_counter()
        run()
        wait(); times.append(1000 * (time.perf_counter() - t))
    out["ms"] = np.array(times[30:])
    return out


def best_time(net, strips=200):
    """Median time per strip in ms, recorded if the card can do that, in 16 bit. Also returns which way was used."""
    gpu = next(net.parameters()).device.type == "cuda"
    if gpu:
        try:
            r = strip_times(net, half=True, strips=strips, recorded=True)
            return float(np.median(r["ms"])), "recorded"
        except RuntimeError as e:
            print("  recording does not work here:", str(e).splitlines()[0], flush=True)
    return float(np.median(strip_times(net, half=gpu, strips=strips if gpu else 5)["ms"])), "started"
