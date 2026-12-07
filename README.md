# Lab 08 — shoplearn: a Q-learning shop that remembers

A command line program for the shop of Lab 07. It trains Q-learning, saves everything it
learned in a checkpoint file, and can continue later in a new session exactly where it
stopped. Training A days and then B more days gives the same Q table, bit for bit, as
training A + B days in one go.

Python 3.12, numpy only. No API key, no GPU.

## Install (from a fresh clone)

```bash
git clone https://github.com/askarulzhan/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# macOS / Linux:          source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest
```

## Train, stop, continue, evaluate

```bash
python -m shoplearn train --fee 200 --days 1234 --seed 1 --out ck.json
python -m shoplearn train --fee 200 --days 1766 --seed 1 --resume ck.json --out ck.json
python -m shoplearn evaluate ck.json
```

`evaluate` prints one JSON object. For this example it shows `"days_trained": 3000`,
`"policy": [3, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0]` and
`"q_sha256": "7ba4d3f10e3250808d26b1323c509b17a1c73004ff97d697396378ea142c11fb"`,
the same as one run of 3000 days:

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out one_go.json
python -m shoplearn evaluate one_go.json
```

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Options of `train`

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer >= 0 | required |
| `--days` | days to train in this run | integer >= 1 | required |
| `--seed` | seed of the run | integer >= 0 | required |
| `--out` | checkpoint to write | path | required |
| `--resume` | checkpoint to continue from | path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` must match the checkpoint; the other three are optional
and must match if given. On any error the program prints a short message, exits with a
non-zero code and does not write `--out`.

## Layout

```
lab08_core.py            the shop and the Lab 07 harness (supplied, unchanged)
shoplearn/learners.py    my three functions from Lab 07
shoplearn/training.py    the Q-learning loop as an object that can stop and continue
shoplearn/checkpoint.py  save / load the checkpoint (JSON, format version, checksum)
shoplearn/cli.py         the command line: train, evaluate, compare
tests/                   pytest tests
.github/workflows/       CI: runs the tests on every push
DESIGN.md                design notes
```