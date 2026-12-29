"""Download the real scenes (about 1.2 GB) into data/ and check that each one can be read.

A scene that is there already is not downloaded again. If one fails, the others go on; run the same command again later.
For every scene the check prints size, number of bands that are good enough, and how clean the scene is (signal divided by its own noise, median band).

run   python -m tools.download
      python -m tools.download --only botswana ksc
"""
import argparse
import os
import time
import traceback
import numpy as np
from iirs import report, scenes

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--only", nargs="*", default=list(scenes.SCENES))
    a = a.parse_args()
    report.start("download")
    rows, out, failed = [], report.load("scenes.json") or {}, []
    print(f"{sum(scenes.SCENES[n]['mb'] for n in a.only)} MB in {len(a.only)} files, into {scenes.DATA}\n", flush=True)
    for name in a.only:
        s = scenes.SCENES[name]
        try:
            scenes.download(name)
            if name in scenes.LABELS:
                scenes.download(name, labels=True)
        except Exception as e:
            print(f"  {name}: download failed ({type(e).__name__}: {e})", flush=True)
            failed.append(name); continue
        try:
            t = time.time()
            x, wave = scenes.load(name)
            snr = x.mean((0, 1), dtype=np.float64) / scenes.own_noise(x)
            out[name] = dict(lines=x.shape[0], pixels=x.shape[1], bands=x.shape[2], bands_in_file=s["bands"], sensor=s["sensor"], role=s["role"], snr=round(float(np.median(snr))),
                             nm=[round(float(wave.min())), round(float(wave.max()))], brightness=round(float(x.mean(dtype=np.float64))), seconds=round(time.time() - t, 1))
            rows.append([name, s["sensor"], s["role"], f"{x.shape[0]} x {x.shape[1]}", f"{x.shape[2]} of {s['bands']}", out[name]["snr"], out[name]["brightness"]])
            print(f"  {name}: fine", flush=True)
        except Exception:
            print(f"  {name}: the file is there but cannot be used\n{traceback.format_exc()}", flush=True)
            failed.append(name)
    print("\n" + report.table(["scene", "sensor", "used for", "lines x pixels", "bands", "signal / own noise", "mean brightness"], rows))
    report.save("scenes.json", out)
    if failed:
        print("\nNot ready: " + ", ".join(failed) + "\nRun the same command again. If a download fails twice, open its address in the browser and save the file in the folder data under the given name:")
        for n in failed:
            print(f"  {os.path.basename(scenes.path_of(n))}   {scenes.SCENES[n]['url']}")
    else:
        print("\nAll scenes are ready.")
