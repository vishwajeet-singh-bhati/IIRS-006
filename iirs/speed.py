"""Time of a network, strip after strip, as it would run on a satellite."""
import time
import numpy as np
import torch
from iirs.networks import example


@torch.no_grad()
def strip_times(net, half=False, strips=300, width=1024, groups=5):
    """Milliseconds for each strip of 8 lines. 5 band groups = 66 bands. The first 30 strips are slower and are left out.
    Returns the times and how many numbers are kept from strip to strip."""
    dev = next(net.parameters()).device
    net = net.eval()
    x = example(net.o, width=width, groups=groups, device=dev)
    if half:
        net, x = net.half(), tuple(t.half() for t in x)
    wait = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
    memory, times = {}, []
    for _ in range(strips + 30):
        wait(); t = time.perf_counter()
        net(*x, memory)
        wait(); times.append(1000 * (time.perf_counter() - t))
    return np.array(times[30:]), sum(v.numel() for v in memory.values())
