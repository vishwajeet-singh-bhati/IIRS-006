"""The linear stage. It removes most of the noise with band statistics and needs no training.

Names as in the proposal
    z = (y - mean) / sigma            noise-scaled bands, the noise has strength 1 in every band
    C = covariance of z,  S = C - I   covariance of the clean signal: noisy minus known noise
    W = 12 strongest directions of S  u = z W are the 12 summary images
    group estimate                    16 noisy bands and the 12 summary images go in, 16 clean bands come out
"""
import numpy as np

K = 12                                                                   # number of summary images


def group_starts(bands, size=16, step=12):
    return [0] if bands <= size else list(range(0, bands - size, step)) + [bands - size]


def covariance(y):
    """Mean and covariance over all pixels, in double precision.
    Filled values take part like all others. Leaving them out pair by pair sounds cleaner, but then every entry comes from other pixels, and the result
    is no covariance matrix any more: on Salinas and Pavia it had negative eigenvalues and the linear stage lost up to 0.6 dB."""
    b = y.shape[-1]
    rows = np.array_split(np.arange(y.shape[0]), max(1, y.shape[0] // 64))
    mean = y.reshape(-1, b).mean(0, dtype=np.float64)
    total = sum((lambda f: f.T @ f)(y[r].reshape(-1, b).astype(np.float64) - mean) for r in rows)
    return mean, total / (y.shape[0] * y.shape[1] - 1)


def noise_strength(cov):
    """Noise of a band = what all other bands cannot predict = 1 / sqrt(inverse covariance on the diagonal)."""
    d = np.sqrt(np.diag(cov))
    r = cov / np.outer(d, d) + 1e-9 * np.eye(len(d))
    return d / np.sqrt(np.diag(np.linalg.inv(r)))


def design(cov, sigma, clean_cov=None):
    """Directions of the summary images and one small matrix per band group.
    clean_cov=None uses noisy data only, as on a satellite. With the clean covariance the result is an upper bound."""
    b = len(sigma)
    scale = np.outer(sigma, sigma)
    s = cov / scale - np.eye(b) if clean_cov is None else clean_cov / scale
    w, v = np.linalg.eigh(s)
    s = (v * np.maximum(w, 0)) @ v.T                                     # negative eigenvalues are set to zero
    basis = v[:, ::-1][:, :K]
    mats = []
    for a in group_starts(b):
        idx = np.arange(a, min(a + 16, b))
        p = np.zeros((b, len(idx) + K)); p[idx, np.arange(len(idx))] = 1; p[:, len(idx):] = basis
        cvv = p.T @ (s + np.eye(b)) @ p
        mats.append((idx, np.linalg.solve(cvv + 1e-6 * np.trace(cvv) / len(cvv) * np.eye(len(cvv)), p.T @ s[:, idx]).astype(np.float32)))
    return basis.astype(np.float32), mats


def rebuild(z, basis, mats):
    """Clean estimate of all bands, still in noise units. Overlapping groups are averaged."""
    u = z @ basis
    total, hits = np.zeros_like(z), np.zeros(z.shape[-1], np.float32)
    for idx, w in mats:
        total[..., idx] += z[..., idx] @ w[:len(idx)] + u @ w[len(idx):]
        hits[idx] += 1
    return total / hits
