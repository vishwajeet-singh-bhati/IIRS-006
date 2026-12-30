"""How far can the corrections of the network be trusted? Decided on board, without a clean image.

A network that has never seen a sensor may correct things that were right. We therefore multiply each of the 12 corrected summary images by a factor between 0 and 1.
The best factor would be   a = mean(error of the linear result * correction) / mean(correction^2)   but the error is not known without a clean image.

Stein's formula (1981) gives it anyway. With s = clean, n = noise of strength 1 and u = s + n (the noisy summary image):
    error of the linear result = lin - s = (lin - u) + n
    mean(n * correction) = how strongly the correction reacts when its own noisy input value is changed a little
The second line holds for noise that is independent from pixel to pixel. The reaction is measured by running the network once more with a small random change (+0.1 or -0.1)
in every pixel. So one additional run of the network is needed, on a part of the data, and three sums for each summary image.

This way of choosing factors is known as SURE-LET (Blu and Luisier 2007), the random change as Monte-Carlo SURE (Ramani, Blu and Unser 2008).

Stripes and banding are not independent from pixel to pixel. What a correction has in common along a line, or along a column within a block of lines, is
therefore left out of the estimate and passed on unchanged: removing stripes and banding is what the network is allowed to do.
"""
import numpy as np
from iirs.linear import rebuild

BLOCK = 64                                                               # lines


def common(t):
    """The part of each image that is the same along a line, or along a column within a block of lines."""
    row = t.mean(1, keepdims=True)
    rest, out = t - row, np.empty_like(t)
    for i in range(0, len(t), BLOCK):
        out[i:i + BLOCK] = rest[i:i + BLOCK].mean(0, keepdims=True)
    return out + row


def factors(d, run, e, change=0.1, seed=0):
    """Sums for the factor, for each block of lines and each of the 12 images. d: a prepared scene, run: runs the network on it, e: its result on d."""
    f = d["full"]
    w = np.random.default_rng(seed).choice(np.float32([-1, 1]), e.shape)
    other = dict(d, u=d["u"] + change * w, lin=d["lin"] + rebuild((change * w) @ f["basis"].T, f["basis"], f["mats"]) @ f["basis"])
    free = lambda t: t - common(t)
    good, mine = d["mask"] < 0.02, free(e)                               # pixels with filled values are left out
    reaction = w * (free(run(other)) - mine) / change
    product, power = (free(d["lin"] - d["u"]) * mine + reaction) * good, mine ** 2 * good
    blocks = lambda t: np.stack([t[i:i + BLOCK].sum((0, 1), dtype=np.float64) for i in range(0, len(t), BLOCK)])
    return blocks(product), blocks(power), mine


def trusted(d, run, e, only_past=True):
    """The corrections after multiplication with the factors, and the factors.
    only_past=True: as on a satellite, every block uses what was learned from the blocks before it. Only the first one has to use its own sums."""
    product, power, free = factors(d, run, e)
    if only_past:
        product, power = (np.concatenate([t[:1], np.cumsum(t, 0)[:-1]]) for t in (product, power))
    else:
        product, power = (np.broadcast_to(t.sum(0), t.shape) for t in (product, power))
    a = np.clip(product / np.maximum(power, 1e-9), 0, 1).astype(np.float32)
    each = np.repeat(a, BLOCK, 0)[:len(e), None]
    return e - free + each * free, a
