# Reproduce the conditioning comparisons

[Results](README.md) · [First protocol](design.md) · [Implementation checks](integration.md) · [Separate Chaitén control](chaiten-328/README.md)

Use the study code and the [frozen-data setup](../enco-tail/reproduce.md#restore-the-frozen-evidence). It defines `work`, `old`, `out` and the single-thread environment. Leave the historical cases in `$old`. Two additional surveys require individual signed case packets and the corresponding fitting tables. All commands assume the repository root, an active Python environment with project dependencies, and a checkout containing the benchmark scripts.

## The two incoming cases

Use the original signed inputs and packets. The [primary Calbuco release](../../../data/audits/calbuco-2015/primary/README.md) has the same site count but different membership. Recover both prior packets from the commit below in a checkout with history. The [posterior table](posterior.csv) records their input and posterior SHA-256 values alongside those of the historical cases. Calbuco and Tajogaite used the [original implementation](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab). The study tested the [integrated implementation](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418) against the prototype and a full scalar Calbuco calculation. Its engine digest was `4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571`.

~~~sh
packets="$work/incoming"
for slug in calbuco-2015 tajogaite-2021
do
  source_dir="eruptions/$slug/results/wrapped-angular-covariance"
  mkdir -p "$packets/$slug"
  for name in report.json posterior.npz earth-integrals.json
  do
    git show "386a8fb7f7222a65d96ef79d29ab0f33e3f326d0:$source_dir/$name" > "$packets/$slug/$name" || exit 1
  done
done
~~~

Use the following alternative only to rebuild missing or superseded packets. Rebuilding includes full fit, drawing, mapping and reporting costs. The command uses a fresh copy of the pinned source tree, including its own registry. In particular, `python -P` prevents the checkout in the current working directory from preceding the source specified in `PYTHONPATH`. Run these commands from the project root with Python 3.12. A regenerated posterior may differ byte-for-byte on a different numerical stack. Compare identifiers before judging a replay and preserve the regenerated hashes.

~~~sh
packets="$work/regenerated"
sources="$PWD/$work/fit-sources"
mkdir -p "$sources/8d94fc05"
git archive 8d94fc05 src data/datasets.json | tar -x -C "$sources/8d94fc05"
PYTHONPATH="$sources/8d94fc05" python -P -m src.empirical_isopach.cli fit \
  "$PWD/data/inputs/calbuco-2015-two-pulses-observations.csv" \
  --name "Calbuco 2015 eruption" --archives "$PWD/data/audits/calbuco-2015/archive-sites.json" \
  --output "$packets/calbuco-2015"
PYTHONPATH="$sources/8d94fc05" python -P -m src.empirical_isopach.cli fit \
  "$PWD/data/inputs/tajogaite-2021-field-surveys-fitting.csv" \
  --name "Tajogaite eruption, La Palma" --archives "$PWD/data/audits/tajogaite-2021/archive-sites.json" \
  --output "$packets/tajogaite-2021"
~~~

## Recheck the implementations

Run the replay commands with the **current comparison scripts** and the pinned model version. The historical reference implementation predates the numerical selector. The new comparison harness requests the reference solver explicitly, keeping the scalar control fixed if a default changes later. Use a subshell to keep the model imports separate from later work.

~~~sh
python -m pytest -q tests/test_enco_ep.py tests/test_enco_backend.py tests/test_enco_conditioning_study.py
results_dir="$out/conditioning"
engine="$PWD/$work/fit-sources/5570b366"
mkdir -p "$engine"
git archive 5570b366 src data/datasets.json | tar -x -C "$engine"
(
export PYTHONPATH="$engine:$PWD"
python -P -m benchmarks.wrapped_angular.enco_ep_benchmark --posterior \
  --root "$old" --packets "$packets" --output "$results_dir/development"
python -P -m benchmarks.wrapped_angular.enco_ep_pairs \
  --root "$old" --packets "$packets" --output "$results_dir/paired"
python -P -m benchmarks.wrapped_angular.enco_ep_labels \
  --root "$old" --packets "$packets" --output "$results_dir/labels"
python -P -m benchmarks.wrapped_angular.enco_backend \
  --root "$old" --packets "$packets" --output "$results_dir/production"
python -P -m benchmarks.wrapped_angular.enco_collect conditioning \
  --source "$results_dir/development" --source "$results_dir/paired" \
  --source "$results_dir/labels" --source "$results_dir/production" \
  --output "$results_dir/tables"
)
~~~

Each calculation accepts repeated `--case SLUG` arguments for subsets. Assembly requires all planned cases, exactly once per file. The label script defaults to Hudson, where the development run found changes. If another replay gives changed labels, run the label script with the corresponding case arguments and investigate those changes before assembling or interpreting the results.

Timings use process CPU time in seconds and include the operations described in the [results](README.md). They depend on hardware, numerical libraries, host contention and memory pressure. The study ran on a shared machine with one BLAS thread, Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1 and pandas 3.1.1. Compare scientific quantities and discrete assignments before using timing ratios.
