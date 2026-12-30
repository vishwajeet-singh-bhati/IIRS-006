"""From a noisy scene to what a network sees. Only noisy data are used for this, as on a satellite.

u        12 summary images of the noisy bands, in noise units
lin      the same 12 images of the linear result. The network predicts the error that is still in them
target   the same 12 images of the clean scene (only for training and scoring)
mask     share of the bands of a pixel that had to be filled in
tokens   for every band group and every 8 x 8 cell: the part of the 16 noisy bands that the summary images do not explain
strength how strong each summary image is, in noise units (large in bright scenes, small in the dark)
shape    27 numbers per pixel and one 12 x 12 table (metric) per scene, from which the spectral angle to the clean scene follows for any correction of
         the 12 images, without storing 200 bands (only for training; see spectral_shape)
"""
import hashlib
import json
import os
import numpy as np
from scipy.ndimage import median_filter
from iirs import scenes
from iirs.linear import covariance, noise_strength, design, rebuild, group_starts
from iirs.noise import CONDITIONS, add_noise, random_noise, asdict

CELL = 8
VERSION = 1                                                              # raise this number when the preparation changes, then the training data are made again
BANK = os.environ.get("IIRS_BANK", os.path.join(scenes.ROOT, "bank"))


def fill(y, lost):
    """Fill lost samples from the nearest good bands, then replace bright hits. Returns the filled scene and the map of filled values."""
    mean = np.where(lost, 0, y).sum((0, 1), dtype=np.float64) / np.maximum((~lost).sum((0, 1)), 1)
    mean = mean.astype(np.float32)
    r, bad = y / mean, lost.copy()
    if lost.any():
        good = ~lost[0]                                                  # dead detectors stay dead for the whole scene
        for c in np.where(lost[0].any(1))[0]:
            ok = np.where(good[c])[0]
            for band in np.where(~good[c])[0]:
                near = np.concatenate([ok[ok < band][-1:], ok[ok > band][:1]])
                weight = 1 / np.abs(near - band)
                r[:, c, band] = (r[:, c, near] * (weight / weight.sum()).astype(np.float32)).sum(-1)

    def neighbours(part):
        p = np.pad(part, ((0, 0), (0, 0), (2, 2)), mode="reflect")
        four = np.sort(np.stack([p[..., :-4], p[..., 1:-3], p[..., 3:-1], p[..., 4:]]), 0)
        return (four[1] + four[2]) / 2, four[3] - four[0]                # median of the four neighbouring bands, and how much they differ
    sample = r[::4, ::2]
    d = sample - neighbours(sample)[0]
    s = 1.4826 * np.median(np.abs(d - np.median(d, (0, 1))), (0, 1))
    for i in range(0, len(r), 64):                                       # in portions, to save memory
        part = r[i:i + 64]
        guess, differ = neighbours(part)
        # a hit is bright and lies far above its neighbours. Where the neighbours differ among themselves it may be a real feature, so the limit is higher there
        hit = part - guess > 6 * s * np.sqrt(0.5 + 0.5 * np.maximum(guess, 0)) + 0.03 + 0.5 * differ
        r[i:i + 64] = np.where(hit, guess, part)
        bad[i:i + 64] |= hit
    return r * mean, bad


def column_filter(y, sigma, width=5, limit=0.05):
    """Remove stripes that all bands share. How much brighter is a column than the median of the five columns around it, over the whole scene?"""
    mean = y.mean((0, 1), dtype=np.float64)
    w = (mean / sigma) ** 2
    bright = np.log(np.maximum((y / mean.astype(np.float32)) @ (w / w.sum()).astype(np.float32), 1e-3))
    d = np.clip(bright - median_filter(bright, (1, width), mode="nearest"), -limit, limit)
    return y / np.exp(np.median(d, 0))[None, :, None].astype(np.float32)


def spectral_shape(x, clean, sigma, basis):
    """x, clean: linear result and clean scene in their own units. A correction e of the summary images changes the spectrum by D e, D = sigma * basis.
    With g = x - clean, n = |clean| and u = clean / n the squared angle is   |g - D e|^2 / n^2 - (u.(g - D e))^2 / n^2   for small angles, so it is enough to keep
    |g|^2, u.g, 1, D'g and D'u, divided by n or n^2. Angles are in units of 0.01 rad (0.57 degrees). Pixels in the dark (below 5% of the mean brightness) get zeros."""
    light = clean.mean(-1)
    use = (light > 0.05 * light.mean()).astype(np.float64)[..., None]
    D = (sigma[:, None] * basis).astype(np.float64)
    out = np.zeros(x.shape[:2] + (3 + 2 * D.shape[1],), np.float32)
    for i in range(0, len(x), 64):
        c = clean[i:i + 64].astype(np.float64)
        g, n = x[i:i + 64] - c, np.linalg.norm(c, axis=-1, keepdims=True).clip(1e-6)
        u = c / n
        parts = [(g ** 2).sum(-1, keepdims=True) / n ** 2 * 1e4, (u * g).sum(-1, keepdims=True) / n * 1e2, 1e4 / n ** 2, g @ D / n ** 2 * 1e4, u @ D / n * 1e2]
        out[i:i + 64] = np.concatenate(parts, -1) * use[i:i + 64]
    return out, (D.T @ D).astype(np.float32)


def prepare(clean, wave, noise, seed, copies=False, columns=True, own=None, shape=False):
    """copies=True: the target is a second noisy version instead of the clean scene (training without clean images)."""
    rng = np.random.default_rng(seed)
    noisy, lost = add_noise(clean, noise, rng, own)
    y, bad = fill(noisy, lost)
    if columns:
        y = column_filter(y, noise_strength(covariance(y)[1]))
    aim = clean
    if copies:                                                           # +e on the input, -e on the target: the noise of the two is independent
        e = noise_strength(covariance(y)[1]).astype(np.float32) * rng.standard_normal(y.shape, dtype=np.float32)
        y, aim = y + e, y - e
    mean, cov = covariance(y)
    sigma = noise_strength(cov)
    basis, mats = design(cov, sigma)
    mean, sigma = mean.astype(np.float32), sigma.astype(np.float32)
    z = (y - mean) / sigma
    u, x = z @ basis, rebuild(z, basis, mats)
    h, w = z.shape[0] // CELL * CELL, z.shape[1] // CELL * CELL
    cells = lambda t: t[:h, :w].reshape(h // CELL, CELL, w // CELL, CELL, -1).mean((1, 3))
    missed, good = cells(z - u @ basis.T) * CELL, cells(~bad)            # noise strength 1 again after averaging 64 pixels
    starts = group_starts(z.shape[-1])
    take = lambda t: np.stack([t[..., a:a + 16] for a in starts], 2)
    strength = np.sqrt(np.maximum((u ** 2).mean((0, 1), dtype=np.float64) - 1, 0.1))
    more = dict(zip(("shape", "metric"), spectral_shape((x * sigma + mean)[:h, :w], clean[:h, :w], sigma, basis))) if shape else {}
    return dict(**more, u=u[:h, :w], lin=(x @ basis)[:h, :w], target=(((aim - mean) / sigma) @ basis)[:h, :w],
                mask=bad[:h, :w].mean(-1, keepdims=True).astype(np.float32), tokens=take(missed).astype(np.float32), token_ok=take(good).mean(-1).astype(np.float32),
                wave=np.array([wave[a:a + 16].mean() for a in starts], np.float32), strength=strength.astype(np.float32),
                full=dict(noisy=noisy[:h, :w], y=y[:h, :w], x=x[:h, :w], bad=bad[:h, :w], clean=clean[:h, :w], mean=mean, sigma=sigma, basis=basis, cov=cov, mats=mats))


def test_case(name, condition, seed=7, columns=True, strict=True):
    """A scene with one of the four fixed test conditions, or with a Noise of your own. strict=True: at least three times the noise that the scene already contains."""
    clean, wave = scenes.load(name)
    return prepare(clean, wave, CONDITIONS[condition] if isinstance(condition, str) else condition, seed, columns=columns, own=scenes.own_noise(clean) if strict else None)


ARRAYS = ("u", "lin", "target", "mask", "tokens", "token_ok", "wave", "strength")
EXTRA = ("shape", "metric")


def bank(names, draws, copies=False, shape=False):
    """Training scenes, prepared once and kept on disk: each scene with `draws` random noise mixtures. Returns a list of folders.
    shape=True adds what the spectral angle needs. The noise is the same with and without it."""
    folders = []
    for name in names:
        loaded = None
        for s in range(draws):
            folder = os.path.join(BANK, f"v{VERSION}_{name}_{s}{'_copies' if copies else ''}{'_shape' if shape else ''}")
            folders.append(folder)
            if os.path.exists(os.path.join(folder, "done.json")):
                continue
            if loaded is None:
                clean, wave = scenes.load(name)
                loaded = clean, wave, scenes.own_noise(clean)
            seed = int(hashlib.md5(f"{name}{s}".encode()).hexdigest()[:8], 16)
            noise = random_noise(np.random.default_rng(seed))
            d = prepare(loaded[0], loaded[1], noise, seed + 1, copies=copies, own=loaded[2], shape=shape)
            os.makedirs(folder, exist_ok=True)
            for k in ARRAYS + (EXTRA if shape else ()):
                np.save(os.path.join(folder, k + ".npy"), d[k])
            with open(os.path.join(folder, "done.json"), "w") as f:
                json.dump(asdict(noise), f)
            print(f"  prepared {name}, draw {s + 1} of {draws}", flush=True)
    return folders


def open_bank(folder):
    """The arrays stay on disk; only the parts that are used are read."""
    return {k: np.load(os.path.join(folder, k + ".npy"), mmap_mode="r") for k in ARRAYS + EXTRA if os.path.exists(os.path.join(folder, k + ".npy"))}
