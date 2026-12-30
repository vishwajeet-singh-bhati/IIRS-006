"""Runs the next steps of PLAN.md one after the other, without anybody at the computer.

After every step the results are committed and pushed, so they can be looked at while the next step runs. The most important steps come first.
If the first check fails, nothing else is started. Later steps are independent: if one fails, the next one runs, and the list at the end says which one failed.
Stop with Ctrl+C at any time. The same command goes on later: finished networks and results are not computed twice.

run   python -m tools.run_plan               everything
      python -m tools.run_plan --list        only shows the steps
      python -m tools.run_plan --start 5     begins at step 5
      python -m tools.run_plan --no-push     keeps the results on this computer
"""
import argparse
import os
import subprocess
import sys
import time
from iirs import report

BEST = "qmcan_64x6_30000steps_seed0"
STEPS = [
    ("experiments.e0_check", "Does everything give the right numbers on this computer? Is the fast attention right?"),
    ("tools.check_pc", "How long does a training step take now?"),
    ("experiments.e8_speed", "Time per strip, new and old attention side by side"),
    ("experiments.e2_classification", "E2 again, without banding"),
    ("experiments.e4_attention --preset full", "The finished full networks once more, now with trust factors. No training"),
    ("experiments.e3_tiles --net " + BEST, "Damage check with the full network"),
    ("experiments.e4_tune", "Weight of the spectral angle in the training, on the validation scene only"),
    ("experiments.e4_attention --preset small --seeds 0 1 2 3 4 --angle auto", "QMCAN against the CNN, small size, five seeds"),
    ("experiments.e4_cost --angle auto", "QMCAN against CNNs that need the same time"),
    ("experiments.e6_parts --preset small --seeds 0 --angle auto", "Which parts of QMCAN are needed?"),
    ("experiments.e2_classification --net " + BEST, "Maps from data cleaned by the full network"),
    ("experiments.e1_compression --net " + BEST, "Size of the data cleaned by the full network"),
    ("experiments.e7_no_clean --preset full --seeds 0", "Training without clean images, full size"),
    ("experiments.e6_parts --preset full --seeds 0 --only no_window no_coarse no_spectral", "The three kinds of attention, full size"),
    ("experiments.e6_parts --preset full --seeds 0", "All parts, full size"),
]


def git(*words):
    r = subprocess.run(["git", *words], cwd=report.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def share(message):
    """Commit and push. Without a connection the results stay here and go up with the next step."""
    git("add", "-A")
    if git("diff", "--cached", "--quiet")[0]:
        return "nothing new to push"
    fine, text = git("commit", "-m", message)
    if fine:
        fine, text = git("push")
    return "pushed" if fine else "NOT pushed: " + (text.splitlines() or ["no message"])[-1]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--list", action="store_true"); a.add_argument("--start", type=int, default=1); a.add_argument("--no-push", action="store_true")
    a = a.parse_args()
    report.stay_awake()
    for i, (command, why) in enumerate(STEPS, 1):
        print(f"{i:3d}  {why}\n     python -m {command}")
    if a.list:
        raise SystemExit
    failed = []
    try:
        for i, (command, why) in enumerate(STEPS, 1):
            if i < a.start:
                continue
            print(f"\n{'#' * 100}\n# Step {i} of {len(STEPS)}, {time.strftime('%H:%M')}: {why}\n{'#' * 100}", flush=True)
            t = time.time()
            code = subprocess.run([sys.executable, "-m", *command.split()], cwd=report.ROOT, env=dict(os.environ, PYTHONUTF8="1")).returncode
            note = f"{(time.time() - t) / 60:.0f} min"
            if code:
                failed.append(i)
                note += ", FAILED"
            print(f"\n# Step {i}: {note}, " + ("not pushed" if a.no_push else share(f"Step {i}: {command.split()[0].split('.')[-1]}{' (failed)' if code else ''}")), flush=True)
            if code and i == 1:
                raise SystemExit("The first check failed, so nothing else was started. Please post the output above in the chat.")
        print("\nAll steps are done." if not failed else f"\nDone. These steps failed: {failed}. Their output is in results/logs.")
    except KeyboardInterrupt:
        print("\nStopped. The same command goes on later; add --start with a number to skip steps.")
