"""Scores. result and clean have the shape (lines, pixels, bands)."""
import numpy as np


def psnr(result, clean):
    """Mean over bands, in dB. The peak is the 99.9th percentile of the band, so that one bright roof does not decide it."""
    peak = np.percentile(clean, 99.9, axis=(0, 1))
    return float((10 * np.log10(peak ** 2 / ((result - clean) ** 2).mean((0, 1), dtype=np.float64))).mean())


def sam(result, clean):
    """Mean spectral angle in degrees, over pixels with at least 5% of the mean brightness (deep water is left out)."""
    light = clean.mean(-1)
    use = light > 0.05 * light.mean()
    a, b = result[use].astype(np.float64), clean[use].astype(np.float64)
    return float(np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1))).mean())


def ssim(result, clean):
    """Mean structural similarity over bands, 7 x 7 windows."""
    from scipy.ndimage import uniform_filter
    f = lambda t: uniform_filter(t, (7, 7, 1), mode="nearest")
    peak = np.percentile(clean, 99.9, axis=(0, 1))
    a, b = result / peak, clean / peak
    ma, mb = f(a), f(b)
    va, vb, ab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return float(((2 * ma * mb + 1e-4) * (2 * ab + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean())


def scores(result, clean):
    return dict(psnr=round(psnr(result, clean), 3), sam=round(sam(result, clean), 4), ssim=round(ssim(result, clean), 5))
