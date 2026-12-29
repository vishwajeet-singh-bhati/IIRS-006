"""Judging single tiles without a clean image: the damage check and the quality score.

Damage check   The linear result of the same tile is the yardstick. A healthy network changes it only a little. So what was removed from the
               noisy data must look alike for both: likeness of neighbouring pixels, strength per band, mean spectrum.
Quality score  How strong is the signal of the tile compared with the error that we expect to be left in it. The expectation starts with the
               average of theory and is changed for each tile by its brightness and by how much was removed from it.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from iirs.linear import group_starts, K

TILE = 32


def tiles_of(shape):
    return [(slice(i, i + TILE), slice(j, j + TILE)) for i in range(0, shape[0] - TILE + 1, TILE) for j in range(0, shape[1] - TILE + 1, TILE)]


def look(removed):
    d = removed - removed.mean(0, keepdims=True)                         # column means out, so stripes do not count
    v = (d ** 2).mean((0, 1)) + 1e-9
    return (d[:, 1:] * d[:, :-1]).mean((0, 1)) / v, (d[1:] * d[:-1]).mean((0, 1)) / v, np.log((removed ** 2).mean((0, 1)) + 1e-9), removed.mean((0, 1))


def distance(removed, yardstick):
    """Five numbers: how differently the network and the linear stage have treated a tile."""
    a, b = look(removed), look(yardstick)
    s = lambda t: np.abs(uniform_filter1d(t, 5, mode="nearest"))         # five bands together, single bands are too noisy to judge
    return np.array([np.abs((a[0] - b[0]).mean()), np.abs((a[1] - b[1]).mean()), s(a[2] - b[2]).max(), s(a[3] - b[3]).max(), s(a[0] - b[0]).max()])


def expected_error(basis, cov, sigma):
    """Error that theory predicts for every band after the linear stage, in noise units (variance)."""
    b = len(sigma)
    s = cov / np.outer(sigma, sigma) - np.eye(b)
    w, v = np.linalg.eigh(s)
    s = (v * np.maximum(w, 0)) @ v.T
    total, hits = np.zeros(b), np.zeros(b)
    for a in group_starts(b):
        idx = np.arange(a, min(a + 16, b))
        p = np.zeros((b, len(idx) + K)); p[idx, np.arange(len(idx))] = 1; p[:, len(idx):] = basis
        c = p.T @ s[:, idx]
        total[idx] += np.diag(s)[idx] - (c * np.linalg.solve(p.T @ (s + np.eye(b)) @ p + 1e-6 * np.eye(len(idx) + K), c)).sum(0); hits[idx] += 1
    return np.maximum(total / hits, 1e-3)


def quality(f, x, error, share=0.4):
    """Score in dB for every tile of a scene. Only on-board data are used.
    f: d["full"] of a prepared scene, x: the cleaned scene, error: expected_error of the bands.
    A bright tile has more photon noise. A tile from which more was removed than from the others has probably lost some signal as well;
    `share` says how much of that surplus is counted as error."""
    tiles, sigma = tiles_of(x.shape[:2]), f["sigma"].astype(np.float64)
    light, removed, signal, filled = [], [], [], []
    for t in tiles:
        ok = ~f["bad"][t]
        light.append(np.maximum(0.5 + 0.5 * x[t].mean((0, 1)) / f["mean"], 0.1))
        r = np.where(ok, (f["y"][t] - x[t]) / f["sigma"], 0).astype(np.float64)
        removed.append((r ** 2).sum((0, 1)) / np.maximum(ok.sum((0, 1)), 1) / light[-1])
        signal.append((x[t].astype(np.float64) ** 2).mean()); filled.append(f["bad"][t].mean())
    light, removed = np.array(light), np.array(removed)
    surplus = removed - removed.mean(0)                                  # on board: compared with the tiles before
    left = (sigma ** 2 * light * (error + share * surplus)).mean(1)
    left = np.maximum(left, 0.3 * (sigma ** 2 * light * error).mean(1)) * (1 + 4 * np.array(filled))
    return 10 * np.log10(np.array(signal) / left)


def true_quality(out, clean):
    """The same with the real error. Only possible in tests, where the clean tile is known."""
    return float(10 * np.log10((clean.astype(np.float64) ** 2).mean() / ((out - clean).astype(np.float64) ** 2).mean()))


def share_in_order(true, score, tie=0.5):
    """Share of pairs in which the better tile also has the higher score. Pairs that differ by less than `tie` dB do not count."""
    true, score = np.asarray(true), np.asarray(score)
    a, b = true[:, None] - true[None], score[:, None] - score[None]
    use = a > tie
    return float((b[use] > 0).mean()) if use.any() else float("nan")
