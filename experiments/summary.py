"""Tables from everything that has been finished so far. Written to results/SUMMARY.md.

run   python -m experiments.summary
"""
import glob
import json
import os
from dataclasses import replace
import numpy as np
from scipy.stats import t as student
from iirs import report
from iirs.networks import Options
from iirs.training import Plan, name_of

T = lambda n: student.ppf(0.975, n - 1) if n > 1 else float("nan")


def runs(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(report.RESULTS, folder, "*.json"))):
        with open(f, encoding="utf-8") as h:
            r = json.load(h)
        if "scores" in r:
            r["key"] = r["name"].rsplit("_seed", 1)[0]; r["seed"] = r["plan"]["seed"]
            out.append(r)
    return out


def gain(r, case, what="network"):
    s = r["scores"].get(case)
    return s[what]["psnr"] - s["linear"]["psnr"] if s and what in s else float("nan")


def best_of(rs):
    """With trust factors if all runs have them."""
    return "network_trusted" if all("network_trusted" in s for r in rs for s in r["scores"].values()) else "network"


def show(values):
    v = np.array([x for x in values if x == x])
    return "-" if not len(v) else f"{v.mean():+.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else "")


def cases(rs):
    return list(dict.fromkeys(c for r in rs for c in r["scores"]))


def plain(r):
    """True for the two networks of E4, False for the variants of E6."""
    o = r["options"]
    return r["name"] == name_of(replace(Options(), net=o["net"], channels=o["channels"], blocks=o["blocks"]), Plan(**r["plan"]))


def kind(r):
    """Runs are only compared if size, steps, crops per step and loss are the same."""
    return r["options"]["channels"], r["options"]["blocks"], r["plan"]["steps"], r["plan"]["batch"], r["plan"].get("angle", 0.0)


def attention():
    """QMCAN against the convolutional network, seed by seed."""
    text, everything = [], runs("e4")
    for size in sorted({kind(r) for r in everything}):
        rs = [r for r in everything if kind(r) == size and plain(r)]
        a, b = {r["seed"]: r for r in rs if r["options"]["net"] == "qmcan"}, {r["seed"]: r for r in rs if r["options"]["net"] == "cnn"}
        text.append(f"### {size[0]} channels, {size[1]} blocks, {size[2]} steps of {size[3]} crops, spectral angle in the loss with weight {size[4]}. Seeds: QMCAN {sorted(a)}, CNN {sorted(b)}")
        for what, title in (("network", "The networks as they are"), ("network_trusted", "With trust factors (iirs/trust.py)")):
            if what == "network_trusted" and best_of(rs) == "network":
                continue
            rows = []
            for c in cases(rs):
                first = next(r for r in rs if c in r["scores"])["scores"][c]
                both = [gain(a[s], c, what) - gain(b[s], c, what) for s in a if s in b]
                d = np.array([x for x in both if x == x])
                wide = T(len(d)) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else 0
                sure = "" if len(d) < 2 else f" (95% range {d.mean() - wide:+.2f} to {d.mean() + wide:+.2f})"
                rows.append([c, f"{first['noisy']['psnr']:.2f}", f"{first['linear']['psnr']:.2f}", show(gain(r, c, what) for r in a.values()), show(gain(r, c, what) for r in b.values()), show(both) + sure if both else "-",
                             show(gain(r, c, what.replace("network", "int8")) - gain(r, c, what) for r in rs), f"{first['perfect']['psnr'] - first['linear']['psnr']:+.2f}",
                             f"{first['linear']['sam']:.3f}, " + ", ".join(f"{np.mean([r['scores'][c][what]['sam'] for r in g.values()]):.3f}" if g else "-" for g in (a, b))])
            text.append(title + "\n\n" + report.table(["unseen scene", "noisy, dB", "linear stage, dB", "gain QMCAN", "gain CNN", "QMCAN minus CNN", "INT8 minus full precision",
                                                       "gain of a perfect network", "degrees: linear, QMCAN, CNN"], rows))
    return "\n## E4. Is attention worth its cost?\n\n" + "\n\n".join(text) if text else ""


def compare(rs, title, base=""):
    if not rs:
        return ""
    cs, keys, what = cases(rs), list(dict.fromkeys(r["key"] for r in rs)), best_of(rs)
    rows = [[k, len([r for r in rs if r["key"] == k])] + [show(gain(r, c, what) for r in rs if r["key"] == k) for c in cs]
            + [f"{np.mean([gain(r, c, what) for r in rs if r['key'] == k for c in r['scores']]):+.3f}"] for k in keys]
    return f"\n## {title}\n\nGain over the linear stage in dB{', with trust factors' if what != 'network' else ''}.\n\n" + report.table(["network", "runs"] + cs + ["mean"], rows)


def parts():
    """One table for each size and loss of which there is more than QMCAN and CNN."""
    everything, text = runs("e4"), []
    for k in sorted({kind(r) for r in everything}):
        rs = [r for r in everything if kind(r) == k]
        if len({r["key"] for r in rs}) > 2:
            text.append(compare(rs, f"E6. Which parts are needed? {k[0]} channels, {k[1]} blocks, {k[2]} steps, weight of the angle {k[4]}"))
    return "\n".join(text)


def no_clean():
    return compare([r for r in runs("e4") if plain(r)] + runs("e7"), "E7. Training without clean images")


if __name__ == "__main__":
    text = "# Results so far\n" + attention() + "\n" + parts() + "\n" + (no_clean() if runs("e7") else "")
    with open(os.path.join(report.RESULTS, "SUMMARY.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(text + "\n\nsaved results/SUMMARY.md")
