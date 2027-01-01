# Cleaning hyperspectral images on board of a satellite

Experiments for the proposal on topic RES-IIRS-2026-006. A linear stage removes most of the noise with simple band statistics. A small network then corrects what is left. The main question is whether the proposed attention network (QMCAN) is better than a plain convolutional network (CNN) of the same cost.

`PLAN.md` lists the experiments, their pass marks and dates.

## Set up once (Windows, PowerShell)

```powershell
python --version                                      # 3.11 to 3.14, 64 bit
python -m venv .venv                                  # own Python folder for this project, nothing else on the computer changes
Set-ExecutionPolicy -Scope Process RemoteSigned -Force  # allows the next line, in this window only
.\.venv\Scripts\Activate.ps1                          # from now on "python" is the one in .venv
pip install torch --index-url https://download.pytorch.org/whl/cu132      # PyTorch with graphics card support, 2 to 3 GB
pip install -r requirements.txt                       # the other packages
python -m tools.check_pc                              # what can this computer do?
python -m tools.download                              # real scenes, about 1.2 GB
```

In every new PowerShell window go to this folder and run the two lines with `Set-ExecutionPolicy` and `Activate.ps1` again. In VS Code the terminal does this by itself if the Python extension is installed.

## Run

`python -m tools.run_plan` runs the next steps of `PLAN.md` without anybody at the computer and pushes the results after every step. Each program can also be started alone:

| command | what it does | time |
|---|---|---|
| `python -m experiments.e0_check` | same numbers here as in the first tests? | 2 min |
| `python -m experiments.e1_compression` | compressed size before and after cleaning | 10 min |
| `python -m experiments.e2_classification` | crop and land cover maps from noisy, cleaned and clean data | 5 min |
| `python -m experiments.e4_attention --preset smoke` | quick test of the training, the numbers mean nothing | 5 min |
| `python -m experiments.e4_attention --preset small` | QMCAN against CNN, small size, 6 networks | see check_pc |
| `python -m experiments.e4_attention --preset full` | the same in the size of the proposal | see check_pc |
| `python -m experiments.e4_tune` | chooses how much the spectral angle counts in the training, on the validation scene only | 8 small networks |
| `python -m experiments.e4_cost` | QMCAN against larger CNNs that need the same time instead of the same number of operations | 7 networks |
| `python -m experiments.e3_tiles` | quality score and damage check, uses a network of E4 | 10 min |
| `python -m experiments.e6_parts --preset small --seeds 0` | leaves out one part at a time | 11 networks |
| `python -m experiments.e7_no_clean --preset full --seeds 0` | training without clean images | 4 networks |
| `python -m experiments.e8_speed` | time per strip on this computer, with single starts and as a recording | 3 min |
| `python -m experiments.summary` | all tables so far, in `results/SUMMARY.md` | seconds |

Training can be stopped with Ctrl+C. The same command continues at the last saved step. Finished networks and results are never computed twice; to repeat one, delete its folder in `runs` and its file in `results`. While a program runs, Windows does not go to sleep, but closing the lid still stops it.

## Share the results

```powershell
git add -A
git commit -m "E1 results"
git push
```

Everything that is printed is also written to `results/logs`, so nothing has to be copied from the terminal. Scenes and prepared training data stay on your computer (`.gitignore`).

## What is where

| file | content |
|---|---|
| `iirs/scenes.py` | the 14 real scenes: where they come from, how they are read, what each may be used for |
| `iirs/noise.py` | the noise we add: photon and read noise, stripes, banding, dead pixels, bright hits |
| `iirs/linear.py` | the linear stage |
| `iirs/prepare.py` | filling of dead pixels, removal of column stripes, input for the networks |
| `iirs/layers.py` | attention, rounding to INT8, memory between two strips |
| `iirs/networks.py` | QMCAN and CNN |
| `iirs/training.py` | training loop |
| `iirs/trust.py` | how far each correction of the network can be trusted, decided on board |
| `iirs/speed.py` | time per strip, and the recording of all jobs of a strip |
| `iirs/evaluate.py` | runs a network over a whole scene, in full precision and in INT8 |
| `iirs/tiles.py` | damage check and quality score of single tiles |
| `iirs/ccsds.py` | size after compression with CCSDS 123 |
| `iirs/metrics.py`, `iirs/report.py` | scores; logs and tables |
| `experiments/`, `tools/` | the programs of the tables above |

## Why it is built like this

* **Strips.** On a satellite the image arrives line by line. The network gets 8 new lines and 8 look-ahead lines, and keeps only a small memory of earlier lines. `e0_check` shows that strip-by-strip operation gives the same result as the training, where all strips are computed at once.
* **Fair comparison.** Both networks see the same crops in the same order. The number of CNN layers is chosen so that both need the same number of operations.
* **Unseen scenes.** Potsdam (sensor EnMAP) and Botswana are never used in training or for choosing settings. No network has seen the sensor EnMAP before.
* **The clean scenes are not perfect.** Every real scene contains some noise. We therefore add at least three times as much, and leave out bands that are mostly noise.
* **Three seeds.** Training depends on chance. Only a difference that is larger than the spread of three runs counts.

* **Two parts of the loss.** The error in noise units treats all bands alike. The spectral angle is computed in the units of the scene, where the bright bands decide the shape of a spectrum. The first runs used the first part only (`--angle` left out). `e4_tune` chooses the weight of the second part on Nefeli.
* **Trust factors.** A network that has never seen a sensor may correct things that were right. Each of the 12 corrected images is therefore multiplied by a factor between 0 and 1, which is estimated from the noisy data of the lines before (`iirs/trust.py`). This costs one more run of the network on part of the data.
* **Attention without writing its weights to memory.** One training step of QMCAN has about 80 million (small) or 340 million (full) attention weights. Writing them out and reading them back about ten times took most of the time of a training step (318 ms, without it 116 ms). `Attention.in_one_go` gives the same result through PyTorch's built-in function, which never stores them. `e0_check` compares both ways.

## If something goes wrong

| message | what to do |
|---|---|
| `running scripts is disabled on this system` | run the line with `Set-ExecutionPolicy` first |
| check_pc says that PyTorch cannot use the graphics card | install the newest NVIDIA driver, restart, run check_pc again |
| `CUDA out of memory`, or a step takes ten times longer than in check_pc | close other programs; use `--batch 4` for **all** networks of the experiment |
| a download fails | run the same command again; it goes on with the missing scenes |
| anything else | push the log; it is in `results/logs` |

## Sources of the scenes

Indian Pines, Salinas, Kennedy Space Center, Cuprite (AVIRIS), Pavia University and Centre (ROSIS), Botswana (Hyperion) and Washington DC Mall (HYDICE) are the public benchmark scenes. Dioni, Loukia, Erato, Nefeli and Kirki (Hyperion) belong to the HyRANK benchmark. Potsdam is the EnMAP example scene of the EnMAP-Box. The addresses are in `iirs/scenes.py`. The scenes are not part of this repository.
