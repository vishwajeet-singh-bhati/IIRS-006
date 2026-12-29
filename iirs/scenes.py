"""The real scenes we use, where they come from, and how they are loaded.

Every scene is returned as (lines, pixels, bands), float32, exactly as recorded. Nothing is smoothed.
The role says what a scene may be used for:
    train   the networks learn from it
    val     we may look at it while choosing settings
    test    only looked at for the final numbers
"""
import os
import urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("IIRS_DATA", os.path.join(ROOT, "data"))
GIT = "https://raw.githubusercontent.com/gokriznastic/HybridSN/master/data/"
BOX = "https://raw.githubusercontent.com/EnMAP-Box/enmap-box/main/enmapbox/exampledata/"
HUB = "https://huggingface.co/datasets/danaroth/"

# name: address, bands in the file, sensor, first and last wavelength (nm, approximate), role, size in MB
# turn=True: the file has the flight direction from left to right (the swath of Hyperion is 256 pixels wide). We turn it, so that lines come one after the other.
SCENES = {
    "indian_pines": dict(url=GIT + "Indian_pines_corrected.mat", bands=200, sensor="AVIRIS", nm=(400, 2500), role="train", mb=6),
    "salinas":      dict(url=GIT + "Salinas_corrected.mat", bands=204, sensor="AVIRIS", nm=(400, 2500), role="train", mb=27),
    "pavia_u":      dict(url=GIT + "PaviaU.mat", bands=103, sensor="ROSIS", nm=(430, 860), role="train", mb=35),
    "potsdam":      dict(url=BOX + "enmap_potsdam.tif", bands=224, sensor="EnMAP", nm=(420, 2450), role="test", mb=29),
    "pavia_c":      dict(url=HUB + "pavia/resolve/main/Pavia.mat", bands=102, sensor="ROSIS", nm=(430, 860), role="train", mb=130),
    "ksc":          dict(url=HUB + "kennedy_space_center/resolve/main/KSC_corrected.mat", bands=176, sensor="AVIRIS", nm=(400, 2500), role="train", mb=57),
    "cuprite":      dict(url=HUB + "cuprite/resolve/main/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat", bands=224, sensor="AVIRIS", nm=(400, 2500), role="train", mb=95),
    "dc_mall":      dict(url=HUB + "washington_dc_mall/resolve/main/dc.tif", bands=191, sensor="HYDICE", nm=(400, 2400), role="train", mb=150),
    "dioni":        dict(url=HUB + "hyrank/resolve/main/TrainingSet/Dioni.tif", bands=176, sensor="Hyperion", nm=(426, 2395), role="train", mb=121, turn=True),
    "loukia":       dict(url=HUB + "hyrank/resolve/main/TrainingSet/Loukia.tif", bands=176, sensor="Hyperion", nm=(426, 2395), role="train", mb=83, turn=True),
    "erato":        dict(url=HUB + "hyrank/resolve/main/ValidationSet/Erato.tif", bands=176, sensor="Hyperion", nm=(426, 2395), role="train", mb=138, turn=True),
    "nefeli":       dict(url=HUB + "hyrank/resolve/main/ValidationSet/Nefeli.tif", bands=176, sensor="Hyperion", nm=(426, 2395), role="val", mb=68, turn=True),
    "kirki":        dict(url=HUB + "hyrank/resolve/main/ValidationSet/Kirki.tif", bands=176, sensor="Hyperion", nm=(426, 2395), role="train", mb=140, turn=True),
    "botswana":     dict(url=HUB + "botswana/resolve/main/Botswana.mat", bands=145, sensor="Hyperion", nm=(426, 2395), role="test", mb=79),
}
FIRST_FOUR = ["indian_pines", "salinas", "pavia_u", "potsdam"]           # the scenes of the tests of 29 December
LABELS = {"indian_pines": GIT + "Indian_pines_gt.mat", "salinas": GIT + "Salinas_gt.mat", "pavia_u": GIT + "PaviaU_gt.mat",
          "botswana": HUB + "botswana/resolve/main/Botswana_gt.mat"}


def path_of(name, labels=False):
    return os.path.join(DATA, os.path.basename(LABELS[name] if labels else SCENES[name]["url"]))


def available(role=None):
    """Scenes that are on this computer."""
    return [n for n, s in SCENES.items() if os.path.exists(path_of(n)) and role in (None, s["role"])]


def download(name, labels=False):
    """Download one file unless it is there already. A half finished file never gets the final name."""
    path = path_of(name, labels)
    if os.path.exists(path):
        return path
    os.makedirs(DATA, exist_ok=True)
    url = LABELS[name] if labels else SCENES[name]["url"]
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as r, open(path + ".part", "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while block := r.read(1 << 20):
            f.write(block); done += len(block)
            step = int(10 * done / total) if total else done >> 24
            if step != shown:
                shown = step
                print(f"  {os.path.basename(path)}  {done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""), flush=True)
    if total and done != total:
        raise IOError(f"{name}: only {done} of {total} bytes arrived. Run the same command again.")
    os.replace(path + ".part", path)
    return path


def largest_array(path):
    """The biggest array in a .mat file, whatever its name is."""
    try:
        from scipy.io import loadmat
        arrays = {k: v for k, v in loadmat(path).items() if isinstance(v, np.ndarray) and v.dtype.kind in "iuf"}
    except NotImplementedError:                                          # newer .mat files are HDF5 files with reversed axes
        import h5py
        with h5py.File(path) as f:
            arrays = {k: np.array(v).T for k, v in f.items() if hasattr(v, "shape") and v.dtype.kind in "iuf"}
    return max(arrays.values(), key=lambda a: a.size)


def bands_last(x, bands, name):
    axis = [i for i, n in enumerate(x.shape) if n == bands]
    if len(axis) != 1:
        axis = [int(np.argmin(x.shape))]
        print(f"note: {name} has shape {x.shape}, expected {bands} bands. Taking axis {axis[0]} as the band axis.")
    return np.moveaxis(x, axis[0], -1)


def own_noise(x):
    """Noise that a scene already contains, per band (noise strength in the units of the scene)."""
    from iirs.linear import covariance, noise_strength
    return noise_strength(covariance(x)[1])


def load(name):
    """Return (scene, wavelengths in nm)."""
    s, path = SCENES[name], path_of(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} is missing. Run: python -m tools.download")
    if path.endswith(".mat"):
        x = largest_array(path)
    else:
        import tifffile
        x = tifffile.imread(path)
    x = bands_last(np.asarray(x), s["bands"], name)
    x = np.ascontiguousarray(x.swapaxes(0, 1) if s.get("turn") and x.shape[0] < x.shape[1] else x, dtype=np.float32)
    wave = np.linspace(*s["nm"], x.shape[-1])
    if name == "potsdam":                                                # drop water vapour, the blue end and bands delivered empty; cut the empty corner
        import tifffile
        import xml.etree.ElementTree as ET
        meta = ET.fromstring(tifffile.TiffFile(path).pages[0].tags["GDAL_METADATA"].value)
        wave = np.array([float(i.text) for i in meta if i.get("name") == "wavelength"])
        keep = (wave > 440) & ~((wave > 1340) & (wave < 1450)) & ~((wave > 1790) & (wave < 1970)) & (wave < 2400)
        keep &= (x > -10000).mean((0, 1)) > 0.5
        x, wave = x[..., keep], wave[keep]
        cols = np.where(~(x <= -10000).any(-1).any(0))[0]
        x = x[:, cols.min():cols.max() + 1]
    elif name not in FIRST_FOUR:                                         # same rule for all other scenes: drop empty bands and bands that are mostly noise
        mean = x.mean((0, 1))
        keep = (mean > 0.02 * np.median(mean)) & (x.std((0, 1)) > 0)
        x, wave = x[..., keep], wave[keep]
        high = np.percentile(x[::4, ::4], 99.9, axis=(0, 1)) * 2         # a few dead or saturated values would spoil the statistics
        x = np.minimum(x, high)
        good = x.mean((0, 1)) / own_noise(x) > 15
        x, wave = x[..., good], wave[good]
    return np.ascontiguousarray(np.maximum(x, 1)), wave


def load_labels(name):
    return largest_array(path_of(name, labels=True)).astype(int)
