"""Everything that is printed is also written to results/logs, so it can be pushed to GitHub and read there."""
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


class Tee:
    def __init__(self, path):
        self.screen, self.file = sys.stdout, open(path, "a", encoding="utf-8", newline="\n")

    def write(self, text):
        self.screen.write(text); self.file.write(text); self.file.flush()

    def flush(self):
        self.screen.flush(); self.file.flush()

    def __getattr__(self, name):
        return getattr(self.screen, name)


def crashed(kind, value, trace):
    """Errors go into the log as well."""
    if kind is KeyboardInterrupt:
        print("\nStopped. The same command goes on where it was.", flush=True)
    else:
        print("".join(traceback.format_exception(kind, value, trace)), flush=True)


def stay_awake():
    """Ask Windows not to go to sleep while this program runs, as a video player does. It ends with the program; no setting is changed."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))


def start(name):
    """Call once at the top of an experiment."""
    stay_awake()
    sys.excepthook = crashed
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")        # the Windows console may use another alphabet
    sys.stdout = Tee(os.path.join(RESULTS, "logs", name + ".txt"))
    print(f"\n===== {name}   {time.strftime('%Y-%m-%d %H:%M')}   code {version()}   {' '.join(sys.argv[1:])}", flush=True)


def version():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "not committed"
    except OSError:
        return "unknown"


def save(relative, data):
    """Write a small result file (json) into results/."""
    path = os.path.join(RESULTS, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)
    print("saved", os.path.relpath(path, ROOT), flush=True)


def load(relative):
    path = os.path.join(RESULTS, relative)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def table(head, rows):
    """A small markdown table, readable in the terminal as well."""
    rows = [[str(c) for c in r] for r in [head] + rows]
    wide = [max(len(r[i]) for r in rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, wide)) + " |"
    return "\n".join([line(rows[0]), "|" + "|".join("-" * (w + 2) for w in wide) + "|"] + [line(r) for r in rows[1:]])
