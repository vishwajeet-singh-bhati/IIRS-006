"""Noise that we add ourselves, so the right answer is known.

Order as in the instrument: photon and read noise, gain error of each detector (stripes), stripes shared by all bands,
slow offsets from line to line (banding), 12-bit rounding, lost pixels, bright hits.
"""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class Noise:
    light: float = 1.0       # 4 means a quarter of the light, so four times more noise relative to the signal
    stripe: float = 0.02     # gain error of every detector (pixel column, band)
    shared: float = 0.0      # gain error that a pixel column has in all bands
    banding: float = 0.0     # offsets from line to line, in noise strengths
    lost: int = 0            # number of bands with runs of dead pixels (5 to 15 pixels, three places, as reported for HySIS)
    hits: float = 0.0        # share of values with a sudden bright hit


CONDITIONS = {
    "normal": Noise(),
    "dark":   Noise(light=4.0),
    "faults": Noise(shared=0.01, hits=0.003),
    "mixed":  Noise(light=2.0, shared=0.01, banding=0.5, lost=10, hits=0.002),
}


def random_noise(rng):
    """A random mixture for training, wider than the test conditions."""
    some = lambda p, high: float(rng.uniform(0, high)) if rng.random() < p else 0.0
    return Noise(light=float(np.exp(rng.uniform(0, np.log(6)))), stripe=float(rng.uniform(0, 0.03)), shared=some(0.5, 0.015),
                 banding=some(0.4, 1.0), lost=int(some(0.4, 16)), hits=some(0.5, 0.005))


def signal_to_noise(bands, light=1.0):
    """Between 8 and 42, depending on the band."""
    return (25 + 17 * np.sin(np.linspace(0, 9, bands) + 1)) / light


def add_noise(clean, n, rng, own=None):
    """Return the noisy scene and a map of lost samples.
    own = noise that the scene already contains. We then add at least three times as much, because the scene also serves as the reference."""
    h, w, b = clean.shape
    mean = clean.mean((0, 1), dtype=np.float64)
    sigma = mean / signal_to_noise(b, n.light)
    if own is not None:
        sigma = np.maximum(sigma, 3 * own)
    normal = lambda size: rng.standard_normal(size, dtype=np.float32)
    gain = 1 + n.stripe * normal((1, w, b)) + (n.shared * normal((1, w, 1)) if n.shared else 0)
    y = clean * gain + sigma.astype(np.float32) * np.sqrt(0.5 + 0.5 * clean / mean.astype(np.float32)) * normal(clean.shape)
    if n.banding:
        step, line = normal((h, 1, b)), np.zeros((h, 1, b), np.float32)
        for i in range(h):                                               # slow drift: each line remembers 90% of the line before
            line[i] = 0.9 * line[i - 1] + 0.436 * step[i] if i else step[i]
        y += line * (n.banding * sigma).astype(np.float32)
    unit = (1.2 * np.percentile(clean[::4, ::4], 99.9, axis=(0, 1)) / 4095).astype(np.float32)
    y = np.round(y / unit) * unit
    lost = np.zeros((1, w, b), bool)
    if n.lost:
        places = rng.integers(0, max(1, w - 15), 3)
        for band in rng.choice(b, min(n.lost, b), replace=False):
            for c in places:
                lost[0, c:c + rng.integers(5, 16), band] = True
        y = np.where(lost, 0, y)
    if n.hits:
        y += (rng.random(clean.shape, dtype=np.float32) < n.hits) * (8 + 17 * rng.random(clean.shape, dtype=np.float32)) * sigma.astype(np.float32)
    return y.astype(np.float32), np.broadcast_to(lost, clean.shape)


def describe(n):
    return ", ".join(f"{k} {v:.3g}" for k, v in asdict(n).items() if v)
