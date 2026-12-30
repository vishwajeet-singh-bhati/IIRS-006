"""E4. The main experiment: is attention worth its cost?

QMCAN and a plain convolutional network with the same number of operations are trained on the same crops and tested on scenes they have never seen.
    potsdam    EnMAP, a sensor that no network has seen
    botswana   Hyperion, a new scene of a sensor that is in the training set

presets   smoke   checks that everything runs, 2 to 5 minutes, the numbers mean nothing
          small   the size of the first tests (32 channels, 3 blocks), about 15 minutes per network on a graphics card
          full    the size of the proposal (64 channels, 6 blocks)
You can stop with Ctrl+C at any time. The same command continues where it was.

run   python -m experiments.e4_attention --preset smoke
      python -m experiments.e4_attention --preset full --angle auto        with the spectral angle in the loss, see e4_tune
"""
import argparse
from dataclasses import replace
from iirs import report, scenes
from iirs.evaluate import calibrate, score
from iirs.networks import Options
from iirs.noise import CONDITIONS
from iirs.prepare import bank
from iirs.training import Plan, name_of, train

PRESETS = {"smoke": (Options(channels=16, blocks=2, heads=2), Plan(steps=60, batch=2, strips=4, draws=1)),
           "small": (Options(channels=32, blocks=3, heads=2), Plan(steps=12000)),
           "full":  (Options(), Plan(steps=30000))}


def run(o, plan, folder, train_scenes, val_scenes, test_scenes, extra="", start_from=None, copies=False, conditions=None):
    """Train one network and score it. Results that exist already are not computed again."""
    if copies:                                                           # without clean images there is no clean spectrum to measure an angle against
        plan = replace(plan, angle=0.0)
    name = name_of(o, plan, extra)
    done = report.load(f"{folder}/{name}.json")
    if done and all("network_trusted" in s for s in done["scores"].values()):
        print(f"{name}: result exists", flush=True)
        return done                                                      # results from before the trust factors are scored again, without new training
    folders = bank(train_scenes, plan.draws, copies=copies, shape=plan.angle > 0)
    net = train(o, plan, folders, bank(val_scenes, 1, shape=True), name, start_from=start_from)
    calibrate(net, folders)
    out = dict(name=name, options=vars(net.o), plan=vars(plan), train=train_scenes, scores={})
    for scene in test_scenes:
        for condition in conditions or CONDITIONS:
            r = score(net, scene, condition)
            out["scores"][f"{scene} {condition}"] = r
            more = lambda k: f"{r[k]['psnr'] - r['linear']['psnr']:+.2f}"
            print(f"  {scene:9s} {condition:7s} linear {r['linear']['psnr']:.2f}  network {more('network')}, with trust factors {more('network_trusted')}, in INT8 {more('int8_trusted')}"
                  f"  angle {r['linear']['sam']:.3f} -> {r['network']['sam']:.3f}, with trust factors {r['network_trusted']['sam']:.3f}", flush=True)
    report.save(f"{folder}/{name}.json", out)
    return out


def arguments(presets=PRESETS):
    a = argparse.ArgumentParser()
    a.add_argument("--preset", choices=list(presets), default="full")
    a.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a.add_argument("--nets", nargs="*", default=["qmcan", "cnn"])
    a.add_argument("--steps", type=int); a.add_argument("--batch", type=int)
    a.add_argument("--angle", type=lambda s: s if s == "auto" else float(s), help="weight of the spectral angle in the loss; auto = the one that e4_tune has chosen")
    a.add_argument("--missing-ok", action="store_true", help="go on although some scenes are missing")
    return a


def setup(a):
    o, plan = PRESETS[a.preset]
    if a.angle == "auto":
        choice = report.load("tune/choice.json")
        if not choice:
            raise SystemExit("--angle auto needs the result of  python -m experiments.e4_tune")
        a.angle = choice["best"]
        print("weight of the spectral angle, as chosen on the validation scene:", a.angle)
    plan = replace(plan, **{k: getattr(a, k) for k in ("steps", "batch", "angle") if getattr(a, k)})
    here = scenes.available()
    if a.preset == "smoke":
        return o, plan, ["indian_pines", "salinas", "pavia_u"], ["pavia_u"], ["potsdam"]
    missing = [n for n in scenes.SCENES if n not in here]
    if missing and not a.missing_ok:                                      # otherwise networks with different training scenes would be compared
        raise SystemExit(f"These scenes are missing: {', '.join(missing)}\nRun  python -m tools.download  first. To go on without them, add --missing-ok to every command.")
    return o, plan, scenes.available("train"), scenes.available("val"), scenes.available("test")


if __name__ == "__main__":
    a = arguments().parse_args()
    report.start(f"e4_{a.preset}")
    o, plan, train_scenes, val_scenes, test_scenes = setup(a)
    print("training scenes:", ", ".join(train_scenes), "\nvalidation:", ", ".join(val_scenes), "\ntest:", ", ".join(test_scenes), flush=True)
    for seed in a.seeds if a.preset != "smoke" else [0]:                  # first all networks with one seed, then the next seed
        for net in a.nets:
            run(replace(o, net=net), replace(plan, seed=seed), "smoke" if a.preset == "smoke" else "e4", train_scenes, val_scenes, test_scenes)
    if a.preset != "smoke":
        from experiments.summary import attention
        print(attention())
