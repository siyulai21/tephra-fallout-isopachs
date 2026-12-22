# Recover the comparison of incomplete sections

[Design](PLAN.md) · [Fit records](fits.jsonl.gz) · [Independent reader](../../../benchmarks/wrapped_angular/partial_archive.py) · [Study driver](../../../benchmarks/wrapped_angular/partial_trial.py)

## Read without a fitted model

Start from the repository root. CPython with the standard library suffices. Do this before launching any new computation. A compressed archive of **116 completed fits** is included. They comprise 12 all-site fits and 104 buffered withholding fits. The empty Mount St Helens quadrant 2 has no test observation for any law. All four laws use the same 29 sets of training and target rows.

```sh
python -IS benchmarks/wrapped_angular/partial_archive.py
```

The archive is a gzip stream of one line per fit in the order specified by `roster()`. A line preserves the decompressed payload of a completed checkpoint, followed by one LF. Its inner SHA-256 covers compact, sorted JSON of `data`, including inputs, ordered sites, engine, code and outcome. The SHA-256 of the complete uncompressed stream is `1c41e70fd84e01a71ce2e8ed8b23577a5952ceca6b26ef5dbafce640aac997a7`. Compression dates and versions are irrelevant to this digest. Check it against the reviewed revision before trusting a transferred archive.

The reader verifies inputs, row identities against source qualifications, memberships against archived partitions, the direction of one-sided score events, component counts for the point model, diagnostic arithmetic, map sums and the registered tolerances. The full baseline check covers 816 predictions at observed sites plus 1,837 withheld predictions, counting the repeated predictions under different validation designs. It uses the original reported-minimum **point** score for baseline replication. The scientific comparison scores a withheld minimum by the probability of reaching its threshold under **every** fit. Fitted volumes and predictive summaries are archived. These records do not preserve every posterior coefficient, selected label identity or random draw. The checks do not establish the accuracy of the initial screening approximation.

## Restore and verify with the original scientific stack

A single checkout of the engine cannot supply the later inputs. Use three source revisions for distinct purposes. Check that each commit is available using `git cat-file -e 'REVISION^{commit}'`. If history is shallow, obtain just the recorded history where authorized. Code from the current branch or a similarly named survey can define a different experiment. Use the [tested numerical environment](../../../requirements-tested.txt) on Linux. In Bash, create an unused directory and extract only the specified paths.

```bash
set -euo pipefail
mkdir -p results
scratch=$(mktemp -d "$PWD/results/exposure.XXXXXXXX")
printf 'Working in %s\n' "$scratch"
engine=5570b366e13399526e18171dbd93b0278c415418
code=726d1d304e5b4cc0537496a584ddad15d3763136
edition=f0615b967d55e9bcadd2a5ea5658d4855e4ca310
git archive "$engine" src | tar -xf - -C "$scratch"
git archive "$code" benchmarks/wrapped_angular/partial_exposure.py \
  benchmarks/wrapped_angular/partial_trial.py tests/test_partial_exposure.py | tar -xf - -C "$scratch"
git archive "$edition" data/inputs/mount-st-helens-1980-reinspection-fitting.csv \
  data/inputs/tajogaite-2021-field-surveys-fitting.csv \
  data/inputs/chaiten-2008-composite-fitting.csv | tar -xf - -C "$scratch"
python -IS benchmarks/wrapped_angular/partial_archive.py --restore "$scratch/records"
(
  cd "$scratch"
  export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
  python -m pytest -q tests/test_partial_exposure.py
  python -m benchmarks.wrapped_angular.partial_trial --output records --verify
)
```

The working directory contains the original driver, the original engine and three public fitting files. The Chaitén reference for these 328 sites is the [earlier comparison](../chaiten-west/before/README.md). Do not substitute the 329-site coastal challenge. Keep the [206-site Mount St Helens](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/README.md) and [282-site La Palma](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/README.md) sets. Check the SHA-256 in [the design](PLAN.md) independently. The original engine identity is `4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571`. The published Mount St Helens and La Palma reports carry a different engine hash. Compare numerical outputs and row membership explicitly.

## Recompute an interrupted study

To recalculate, use a **different** destination from `records` above, even for a single test. The commands below start in the repository root after the previous block. In a new shell set `scratch` to the same absolute path after confirming its contents. If the archive is missing, run just the extraction and unit-test steps above before calculating.

```bash
(
  cd "$scratch"
  export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
  python -m benchmarks.wrapped_angular.partial_trial --output replicate \
    --case mount-st-helens-1980 --law point --stage all
  python -m benchmarks.wrapped_angular.partial_trial --output replicate \
    --case mount-st-helens-1980 --law point --stage all --verify
)
```

The unit on disk is one case, correction power, observation law and data split. Check active ownership before resuming an unfinished directory. A compatible checkpoint is checked and reused. An interruption before its final write can require rerunning that fit. Never merge incompatible units or overwrite an original reference. For the rest, remove the case, law and stage selectors and keep power 12. The driver verifies each existing record and computes missing units. End by repeating with `--verify`. From the current repository root, compare against all released baselines with

```bash
python -IS benchmarks/wrapped_angular/partial_archive.py --source "$scratch/replicate"
```

To retain a separate verified copy, append `--save "$scratch/replicate.jsonl.gz"`. Compare the plain record hash and, if it differs, the inputs, memberships, diagnostic flags and numerical differences for each prediction. A different digest requires review. Preserve the historical records unchanged. Reruns at a different power belong to a separate sensitivity analysis.
