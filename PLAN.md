# Plan of the experiments

| no. | question | passed if | command | needs | dates |
|---|---|---|---|---|---|
| E0 | Does the code give the same numbers on this computer? | it prints "Everything works" | `python -m experiments.e0_check` | processor | 29 Dec |
| E1 | Is there a gain on the downlink? | "sent" is smaller than "noisy" on every scene | `python -m experiments.e1_compression` | processor | until 3 Jan |
| E2 | Does cleaning help later analysis? | accuracy of the cleaned data is above that of the noisy data by more than the spread | `python -m experiments.e2_classification` | processor | until 3 Jan |
| E3 | Can the satellite judge its own tiles? | 90% of the pairs in the right order; 95% of damaged tiles noticed with at most 5% false alarms | `python -m experiments.e3_tiles` | processor, a network of E4 | until 10 Jan |
| **E4** | **Is attention worth its cost?** | QMCAN beats the CNN of equal cost on unseen, difficult scenes by more than the spread of three runs | `python -m experiments.e4_attention --preset full` | graphics card | 4 to 10 Jan |
| E5 | Can we reach the best published result (ICVL mixed noise, 39.4 dB and 0.081 rad)? | both values reached with the same data, noise and metric code | comes later | graphics card, 28 GB of data, Linux or WSL | 11 to 17 Jan |
| E6 | Which parts of QMCAN are needed? | a part stays only if the result gets worse without it | `python -m experiments.e6_parts --preset small --seeds 0 --angle auto`, later `full` | graphics card | 11 to 17 Jan |
| E7 | Can we train without clean images? | less than 1 dB behind training with clean images | `python -m experiments.e7_no_clean --preset full --seeds 0` | graphics card | 11 to 17 Jan |
| E4, cost | What does a CNN reach in the same time? | no pass mark; it is reported next to E4 | `python -m experiments.e4_cost --angle auto` | graphics card | 30 Dec to 3 Jan |
| E8 | How fast is it? | 230 lines/s for PRISMA-type data; 45.5 lines/s for HySIS with both instruments | `python -m experiments.e8_speed` | now: this computer; later: Jetson Orin Nano and a power meter | 18 to 24 Jan |

18 January: decide how the results enter the proposal. 29 January: submit.

## Results so far (30 December)

| no. | result |
|---|---|
| E0 | Same numbers on the workstation (RTX 2000 Ada, 16 GB) as in the first tests. |
| E1 | Passed. With mask and raw tiles, 24 to 54% less data on all 14 scenes and with all four kinds of noise. |
| E2 | Cleaning raised the accuracy in all 12 cases. On Botswana in normal light the gain is within the spread (+0.5 ± 3.9 points). The "mixed" cases have to be repeated, see below. |
| E4 small | QMCAN is better than the CNN with the same number of operations in all 8 tests, by 0.05 to 0.30 dB. In the two "mixed" tests the 95% range includes zero. |
| **E4 full** | **Passed. QMCAN is better in all 8 tests, by 0.09 to 0.40 dB with three seeds each.** Only for Potsdam with mixed noise does the 95% range include zero (-0.02 to +0.19). Against the linear stage QMCAN gains 0.27 to 1.44 dB and lowers the spectral angle in every test; the CNN gains 0.08 to 1.11 dB and raises the angle on Potsdam in normal light and with faults. |
| E3 | Passed. 93.5% of the tile pairs in the right order within a scene (goal 90%), 99.5% of the damaged tiles noticed with 3.6% false alarms (goal 95% and 5%). |
| E8 | 1 Jan, RTX 2000 Ada, strip by strip: QMCAN 18.4 ms (32 bit, before: 34.9 ms), the CNN with the same number of operations 3.5 ms. The limit is 34.7 ms. On a Jetson board, which is several times slower, this is probably still too slow, see below. |

What came up in these runs, and what was changed:

1. **Banding made E2 look too good.** It gives every line its own offset, and training and test pixels lie in the same lines. E2 now uses the mixed noise without banding. The accuracies fall, the gain from cleaning gets larger.
2. **QMCAN was ten times slower than the CNN** with the same number of operations. There are two reasons. In training, where many crops are computed at once, most of the time went into writing the attention weights to memory; without storing them a training step takes 116 instead of 318 ms. Strip by strip, as on a satellite, the strips are small and there seems to be another reason: QMCAN gives the graphics card about 1,000 small jobs per strip, the CNN about 120. If every start of a job takes about 17 millionths of a second, this explains the times of all networks that were measured. Update 3 needs only about 740 jobs. It also tests the explanation: in a second measurement the card records all jobs once and repeats them by itself (`iirs/speed.py`), so that the starts cost almost nothing. `e4_cost` also compares QMCAN with CNNs that need the same time.
3. **On an unseen sensor both networks corrected things that were right.** In normal light the spectral angle on Potsdam rose from 0.93 to 0.96 degrees. `iirs/trust.py` now estimates on board, from noisy data only, how far each correction can be trusted. In 12 tests with three networks this always kept or raised the PSNR (Potsdam, normal light: QMCAN +0.05 to +0.14 dB, CNN -0.03 to +0.05 dB). For the full networks the factors matter less: QMCAN keeps almost all of its corrections (factors near 1), the CNN gains up to 0.06 dB. They are a safety net. The idea came from looking at Potsdam, so Botswana is the independent test for it.
4. **The training used only the first part of the loss in the proposal.** The spectral angle has been added, and `e4_tune` chooses its weight on Nefeli. In a first trial with two training scenes it brought nothing, so the answer may be zero.

## Order from here

`python -m tools.run_plan` does all of this one after the other and pushes the results after every step. `--list` shows the steps.

1. `check_pc`, `e0_check` and `e8_speed` with the new code.
2. E2 again.
3. `e4_tune`, then E4 small with five seeds and the chosen weight (`--angle auto`).
4. `e4_cost` and E6 small.
5. E4 full: the same command scores the finished networks again, now with trust factors. If the chosen weight is not zero, E4 full once more with `--angle auto`.
6. E3 with the full network, E1 and E2 with `--net`, then E7.

If only one experiment can be finished, it should be E4 full.

## Rules that keep the result honest

* Settings are chosen on the validation scene (Nefeli), never on Potsdam or Botswana.
* The same number of steps, crops and seeds for all networks that are compared.
* "Equal cost" means an equal number of operations. The comparison at equal time is reported next to it, also if QMCAN loses there.
* A result that does not help us is reported as well. If the CNN is as good as QMCAN, the proposal says so and presents attention as an open question with a decision in month 18.

## Changed since the first plan

* EnMAP is not used for training. This way Potsdam stays a sensor that no network has seen, which makes the test harder.
* E3 needs a trained network, so its second part comes after E4 small.

## What E1 and E3 cannot show

* E1 compares sizes with the lossless coder. The cleaned image is smaller partly because it contains less noise and partly because the linear stage smooths it a little, so E1 has to be read together with the error of the cleaned image.
* In E3 we made the damage ourselves. Real faults may look different.
