"""E7. Can the network learn without clean images?

From one noisy scene two versions are made: one with extra noise added, one with the same noise subtracted. The noise of the two is independent,
so the second one can serve as the target although it is noisy itself.
    clean    training with clean targets (this is the network of E4)
    copies   the same training scenes, but with noisy targets only
    adapted  the network of E4, then a short training on noisy copies of the TEST scenes. No clean image of them is used.
             The noise of the final test is a new one, so the network cannot have learned it by heart.
run   python -m experiments.e7_no_clean --preset full --seeds 0
"""
from dataclasses import replace
from experiments.e4_attention import arguments, run, setup
from iirs import report
from iirs.training import name_of

if __name__ == "__main__":
    a = arguments().parse_args()
    report.start(f"e7_{a.preset}")
    o, plan, train_scenes, val_scenes, test_scenes = setup(a)
    folder = "smoke" if a.preset == "smoke" else "e4"
    for seed in a.seeds if a.preset != "smoke" else [0]:
        for net in a.nets:
            q, p = replace(o, net=net), replace(plan, seed=seed)
            run(q, p, folder, train_scenes, val_scenes, test_scenes)
            run(q, p, folder.replace("e4", "e7"), train_scenes, val_scenes, test_scenes, extra="copies", copies=True)
            run(q, replace(p, steps=max(20, p.steps // 6), rate=2e-4), folder.replace("e4", "e7"), test_scenes, val_scenes, test_scenes, extra="adapted", copies=True, start_from=name_of(q, p))
    if a.preset != "smoke":
        from experiments.summary import no_clean
        print(no_clean())
