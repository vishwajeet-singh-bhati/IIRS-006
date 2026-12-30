"""E4, preparation. How strongly should the spectral angle count in the training?

The first runs were trained on the error in noise units only. The proposal has a second part in the loss, the spectral angle. Its weight is chosen here, with small
networks and only on the validation scene Nefeli. Potsdam and Botswana are not touched, otherwise they would no longer be unseen scenes.
Rule, fixed before the runs: the weight with the smallest angle among those that lose at most 0.05 dB against weight 0, mean over both networks and all four kinds of noise, with trust factors (iirs/trust.py).

run   python -m experiments.e4_tune          (8 new networks, the two with weight 0 come from E4 small)
"""
from dataclasses import replace
import numpy as np
from experiments.e4_attention import arguments, run, setup
from iirs import report

WEIGHTS = (0.0, 0.02, 0.05, 0.1, 0.2)

if __name__ == "__main__":
    a = arguments(); a.set_defaults(preset="small", seeds=[0]); a.add_argument("--weights", type=float, nargs="*", default=list(WEIGHTS))
    a = a.parse_args()
    report.start("e4_tune")
    o, plan, train_scenes, val_scenes, _ = setup(a)
    rows, table = [], {}
    for w in a.weights:
        for net in a.nets:
            rs = [run(replace(o, net=net), replace(plan, seed=s, angle=w), "tune" if a.preset != "smoke" else "smoke_tune", train_scenes, val_scenes, val_scenes) for s in a.seeds]
            mean = lambda what, value: float(np.mean([s[what][value] - s["linear"][value] for r in rs for s in r["scores"].values()]))
            table[(w, net)] = mean("network_trusted", "psnr"), mean("network_trusted", "sam")
            rows.append([w, net, f"{table[w, net][0]:+.3f}", f"{table[w, net][1]:+.4f}", f"{mean('network', 'psnr'):+.3f}", f"{mean('network', 'sam'):+.4f}"])
    print("\nChange against the linear stage on the validation scene, mean over the four kinds of noise\n")
    print(report.table(["weight of the angle", "network", "PSNR with trust factors, dB", "angle with trust factors, degrees", "PSNR without, dB", "angle without, degrees"], rows))
    both = {w: np.mean([table[w, n] for n in a.nets], 0) for w in a.weights}
    allowed = [w for w in a.weights if both[w][0] >= both[a.weights[0]][0] - 0.05]
    best = min(allowed, key=lambda w: both[w][1])
    print(f"\nChosen: weight {best}  (PSNR {both[best][0] - both[a.weights[0]][0]:+.3f} dB and angle {both[best][1] - both[a.weights[0]][1]:+.4f} degrees against weight {a.weights[0]})")
    report.save("tune/choice.json" if a.preset != "smoke" else "smoke_tune/choice.json", dict(best=best, change={str(w): [round(float(x), 4) for x in v] for w, v in both.items()}))
