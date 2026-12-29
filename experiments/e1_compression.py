"""E1. Is there a gain on the downlink? Compressed size with CCSDS 123 before and after cleaning, same settings for all. A few minutes, no graphics card.

What is counted for the cleaned scene: the cleaned bands, one bit per filled value for the mask, and 2% of the tiles sent raw as well.
Add --net NAME (a folder in runs/) to include a trained network.
"""
import argparse
import numpy as np
from iirs import report, scenes
from iirs.ccsds import encode
from iirs.evaluate import bands, run_scene
from iirs.noise import CONDITIONS
from iirs.prepare import test_case

RAW_SHARE = 0.02

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--scenes", nargs="*"); a.add_argument("--net", default="")
    a = a.parse_args()
    report.start("e1_compression")
    net = None
    if a.net:
        from iirs.training import load
        net = load(a.net)
    rows, out = [], {}
    for name in a.scenes or scenes.available():
        for condition in CONDITIONS:
            d = test_case(name, condition)
            f = d["full"]
            unit = 1.2 * np.percentile(f["clean"], 99.9, axis=(0, 1)) / 4095                              # the same 12-bit scale for all versions
            digital = lambda x: np.clip(np.round(x / unit), 0, 4095).astype(np.int64)
            versions = {"noisy": f["noisy"], "linear": bands(d), "clean": f["clean"]}
            if net is not None:
                versions["network"] = bands(d, run_scene(net, d))
            size = {k: encode(digital(v))[0] / f["clean"].size for k, v in versions.items()}
            sent = size["network" if net is not None else "linear"] + (f["bad"].mean() if f["bad"].any() else 0) + RAW_SHARE * size["noisy"]
            out[f"{name}_{condition}"] = {k: round(float(v), 3) for k, v in dict(size, sent=sent).items()}
            rows.append([name + (" *" if net is not None and scenes.SCENES[name]["role"] == "train" else ""), condition] + [f"{size[k]:.2f}" for k in versions] + [f"{sent:.2f}", f"{100 * (1 - sent / size['noisy']):.0f}%"])
            print(f"  {name} {condition} done", flush=True)
    print("\nBits per value (12 before compression). 'sent' = cleaned + mask + 2% raw tiles.\n")
    print(report.table(["scene", "noise"] + list(versions) + ["sent", "saved"], rows))
    if net is not None:
        print("\n* The network was trained on this scene, so its result here is too good.")
    report.save("e1/compression.json" if net is None else "e1/compression_network.json", out)
