"""E6. Which parts of QMCAN are needed? One thing is changed at a time, everything else stays as in E4. Same scenes, same crops, same number of steps.

Run E4 with the same preset (and the same --angle) first. One variant takes as long as one network of E4.
run   python -m experiments.e6_parts --preset small --seeds 0 --angle auto
      python -m experiments.e6_parts --preset full --seeds 0 --angle auto
      python -m experiments.e6_parts --preset full --seeds 0 --only relu tokens84
"""
from dataclasses import replace
from experiments.e4_attention import arguments, run, setup
from iirs import report

VARIANTS = {
    "complete": {}, "no_conditioning": dict(conditioned=False), "relu": dict(kind="relu"),
    "tokens168": dict(tokens=168), "tokens84": dict(tokens=84), "ahead4": dict(ahead=4), "ahead0": dict(ahead=0),
    "no_window": dict(without="window"), "no_coarse": dict(without="coarse"), "no_spectral": dict(without="spectral"),
    "cnn_ahead0": dict(net="cnn", ahead=0),
}

if __name__ == "__main__":
    a = arguments(); a.add_argument("--only", nargs="*", default=list(VARIANTS))
    a = a.parse_args()
    report.start(f"e6_{a.preset}")
    o, plan, train_scenes, val_scenes, test_scenes = setup(a)
    for seed in a.seeds if a.preset != "smoke" else [0]:
        for v in a.only:
            run(replace(o, **VARIANTS[v]), replace(plan, seed=seed), "smoke" if a.preset == "smoke" else "e4", train_scenes, val_scenes, test_scenes)
    if a.preset != "smoke":
        from experiments.summary import parts
        print(parts())
