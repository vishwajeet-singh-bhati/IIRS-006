# Plan of the experiments

| no. | question | passed if | command | needs | dates |
|---|---|---|---|---|---|
| E0 | Does the code give the same numbers on this computer? | it prints "Everything works" | `python -m experiments.e0_check` | processor | 29 Dec |
| E1 | Is there a gain on the downlink? | "sent" is smaller than "noisy" on every scene | `python -m experiments.e1_compression` | processor | until 3 Jan |
| E2 | Does cleaning help later analysis? | accuracy of the cleaned data is above that of the noisy data by more than the spread | `python -m experiments.e2_classification` | processor | until 3 Jan |
| E3 | Can the satellite judge its own tiles? | 90% of the pairs in the right order; 95% of damaged tiles noticed with at most 5% false alarms | `python -m experiments.e3_tiles` | processor, a network of E4 | until 10 Jan |
| **E4** | **Is attention worth its cost?** | QMCAN beats the CNN of equal cost on unseen, difficult scenes by more than the spread of three runs | `python -m experiments.e4_attention --preset full` | graphics card | 4 to 10 Jan |
| E5 | Can we reach the best published result (ICVL mixed noise, 39.4 dB and 0.081 rad)? | both values reached with the same data, noise and metric code | comes later | graphics card, 28 GB of data, Linux or WSL | 11 to 17 Jan |
| E6 | Which parts of QMCAN are needed? | a part stays only if the result gets worse without it | `python -m experiments.e6_parts --preset full --seeds 0` | graphics card | 11 to 17 Jan |
| E7 | Can we train without clean images? | less than 1 dB behind training with clean images | `python -m experiments.e7_no_clean --preset full --seeds 0` | graphics card | 11 to 17 Jan |
| E8 | How fast is it? | 230 lines/s for PRISMA-type data; 45.5 lines/s for HySIS with both instruments | `python -m experiments.e8_speed` | now: this computer; later: Jetson Orin Nano and a power meter | 18 to 24 Jan |

18 January: decide how the results enter the proposal. 29 January: submit.

## Order

1. E0 and the quick test of E4 (`--preset smoke`). They show that everything runs.
2. E1 and E2. They need no graphics card and give two results for the proposal at once.
3. E4 small. It takes a fraction of the time of E4 full and tells us whether anything in the training has to be changed.
4. E4 full, overnight. Then E3 with the trained network, and E1 and E2 once more with `--net` and the name of its folder in `runs`.
5. E6 and E7.

If only one experiment can be finished, it should be E4.

## Rules that keep the result honest

* Settings are chosen on the validation scene (Nefeli), never on Potsdam or Botswana.
* The same number of steps, crops and seeds for all networks that are compared.
* A result that does not help us is reported as well. If the CNN is as good as QMCAN, the proposal says so and presents attention as an open question with a decision in month 18.

## Changed since the first plan

* EnMAP is not used for training. This way Potsdam stays a sensor that no network has seen, which makes the test harder.
* E3 needs a trained network, so its second part comes after E4 small.

## What E1 and E3 cannot show

* E1 compares sizes with the lossless coder. The cleaned image is smaller partly because it contains less noise and partly because the linear stage smooths it a little, so E1 has to be read together with the error of the cleaned image.
* In E3 we made the damage ourselves. Real faults may look different.
