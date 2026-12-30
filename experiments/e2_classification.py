"""E2. Does cleaning help later analysis? Crop and land cover classification on noisy, cleaned and clean data. About 10 minutes, no graphics card.

Training and test pixels come from different blocks of 16 x 16 pixels. Training pixels closer than 3 pixels to a test block are not used.
Classifier: support vector machine on the plain spectra. The same pixels are used for all versions of the data, five different splits.
"mixed" is used without banding here. Banding gives every line its own offset, and training and test pixels lie in the same lines, so the classifier could learn
the line instead of the material. With banding the noisy Indian Pines scene reached 51.0% instead of 40.5%, more than it should.
Add --net NAME to include a trained network, in full precision and in INT8. Its result counts only on scenes it was not trained on (Botswana).
"""
import argparse
from dataclasses import replace
import numpy as np
from iirs import report, scenes
from iirs.evaluate import bands, run_scene
from iirs.noise import CONDITIONS
from iirs.prepare import test_case

CASES = {"normal": CONDITIONS["normal"], "dark": CONDITIONS["dark"], "mixed, no banding": replace(CONDITIONS["mixed"], banding=0.0)}


def split(labels, rng, block=16, gap=3, share=0.5):
    """Blocks are given to training or test at random. Returns two maps."""
    h, w = labels.shape
    pick = rng.random((h // block + 1, w // block + 1)) < share
    test = ~np.kron(pick, np.ones((block, block), bool))[:h, :w]
    from scipy.ndimage import binary_dilation
    near = binary_dilation(test, iterations=gap)
    return ~near & (labels > 0), test & (labels > 0)


def some(where, labels, rng, most):
    """At most `most` pixels of every class."""
    out = []
    for c in np.unique(labels[where]):
        i = np.argwhere(where & (labels == c))
        out.append(i[rng.permutation(len(i))[:most]])
    return np.concatenate(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--net", default=""); a.add_argument("--splits", type=int, default=5)
    a = a.parse_args()
    report.start("e2_classification")
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    net = None
    if a.net:
        from iirs.training import load
        from iirs.evaluate import calibrate, set_mode
        from iirs.prepare import bank
        net = load(a.net); calibrate(net, bank(scenes.available("train")[:3], 1))
    rows, out = [], {}
    seen = lambda n: " *" if net is not None and scenes.SCENES[n]["role"] == "train" else ""
    for name in [n for n in scenes.LABELS if n in scenes.available()]:
        try:
            scenes.download(name, labels=True)
        except OSError as e:
            print(f"  {name}: the labels could not be downloaded ({e}), left out"); continue
        for condition, noise in CASES.items():
            d = test_case(name, noise)
            f = d["full"]
            labels = scenes.load_labels(name)[:f["clean"].shape[0], :f["clean"].shape[1]]
            versions = {"noisy": f["noisy"], "linear": bands(d), "clean": f["clean"]}
            if net is not None:
                versions["network"] = bands(d, run_scene(net, d)); set_mode(net, "int8")
                versions["int8"] = bands(d, run_scene(net, d)); set_mode(net, "off")
            right = {k: [] for k in versions}
            for s in range(a.splits):
                rng = np.random.default_rng(s)
                train, test = split(labels, rng)
                shared = np.intersect1d(np.unique(labels[train]), np.unique(labels[test]))                # classes that appear in both parts
                keep = np.isin(labels, shared)
                i, j = some(train & keep, labels, rng, 150), some(test & keep, labels, rng, 500)
                for k, x in versions.items():
                    model = make_pipeline(StandardScaler(), SVC(C=100, gamma="scale")).fit(x[i[:, 0], i[:, 1]], labels[i[:, 0], i[:, 1]])
                    guess, truth = model.predict(x[j[:, 0], j[:, 1]]), labels[j[:, 0], j[:, 1]]
                    right[k].append(np.mean([(guess[truth == c] == c).mean() for c in shared]) * 100)     # every class counts the same
            out[f"{name}_{condition}"] = {k: [round(v, 2) for v in r] for k, r in right.items()}
            best = "linear" if net is None else "network"
            gain = np.array(right[best]) - np.array(right["noisy"])                                       # split by split, because some splits are harder than others
            spread = lambda v, sign="": f"{np.mean(v):{sign}.1f} ± {np.std(v, ddof=1):.1f}"
            rows.append([name + seen(name), condition] + [spread(right[k]) for k in versions] + [spread(gain, "+")])
            print(f"  {name} {condition} done", flush=True)
    print("\nMean accuracy over classes in %, mean and spread of the splits.\n")
    print(report.table(["scene", "noise"] + list(versions) + [f"{best} minus noisy"], rows))
    if net is not None:
        print("\n* The network was trained on this scene, so its result here is too good.")
    report.save("e2/classification.json" if net is None else "e2/classification_network.json", out)
