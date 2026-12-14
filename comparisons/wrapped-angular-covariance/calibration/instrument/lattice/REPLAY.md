# Reproduce the saturation footprint comparison

The [study](README.md) is complete. **Replay the stored masks first.** It takes seconds and recovers all reported spatial scores without fitting a model. Rebuilding probabilities at every grid point is a different, much larger calculation.

## A short independent check

With standard Python 3.11 or 3.12, run the [independent arithmetic check](../../../../../benchmarks/wrapped_angular/ordinal_audit.py) from the project root.

~~~sh
python -IS benchmarks/wrapped_angular/ordinal_audit.py
~~~

It reads only [ordinal.zip](ordinal.zip) and four tables. In a restricted checkout use `--root DIRECTORY` with the folder containing the ZIP and the `tables/` subdirectory. Supply [shift changes](tables/shift_changes.csv.gz), [pair changes](tables/pair_changes.csv), [case signs](tables/sensitivity.csv) and [overall signs](tables/persistence.csv) in that subdirectory. Verify the edition against a trusted commit first.

The script checks the ZIP hash, matches the grids to their original seeds and counts simultaneous membership in five thickness bands for the truth and each arm. It rescales the saved positive area weights to integers and keeps all ratios and differences as exact fractions until display. It checks the 1,728 shift changes, 864 pair changes and sign summaries against the saved tables. This calculation starts from classified cells. It can check how the comparisons were aggregated. It cannot independently establish the original probability margins, spatial accuracy, sampling error or continuous field.

## Replay from a clean checkout

Use the [tested environment](../../../../../requirements-tested.txt) at the repository root with assertions enabled. The [reader](../../../../../benchmarks/wrapped_angular/lattice/replay.py) uses Python and NumPy. The [figure](../../../../../benchmarks/wrapped_angular/lattice/figure.py) also needs Matplotlib. No Git history, private inputs or stored fitted model is needed for this step.

~~~bash
set -eu
code=benchmarks/wrapped_angular/lattice
python -I -B "$code/replay.py"
python -m pytest -q tests/test_calibration_instrument_lattice.py tests/test_ordinal_audit.py
out=$(mktemp -d)
python -I -B "$code/replay.py" --write-new "$out/check"
python -I -B "$code/figure.py" --tables "$out/check/tables" "$out/figure.png"
~~~

The first command verifies 36 units, 2,592 unit scores, 1,728 paired changes and 4,800 comparisons under each of three cutoff rules. The second replay retains [tables](tables/SHA256SUMS) and the [arithmetic check](guard/SHA256SUMS) at a new destination. Plain table bytes must match. Compressed tables may differ only in compression if the decompressed bytes agree. The two manifests preserve historical hashes. The chart verifies the twelve case means and four pair means per grid size against three source tables. Fonts and renderer versions can change pixels.

The reader checks the [original grids and surveys](../../synthetic/inputs.npz), [point archive](../../synthetic/local-direction.zip), [supplemental archive](../instrument.zip) and [original spatial scores](../resolution.csv) from the combined public release at `29d84c0fe08b7f368d34a0051814ded0feb09c1e`. It matches all 36 selected units by role and digest. A name ending in `-capped` denotes a saturated point in the first archive and a lower limit in the second. The extra point control repeats one fit and earns no extra weight. To check all 84 reference and 13 supplemental fits, including their volume diagnostics, follow the [earlier release checks](../RECOVERY.md#verify-the-published-comparison).

## What the compact archive contains

[ordinal.zip](ordinal.zip) has SHA-256 `1ea026f486aa5f6dba4004f786c8cd3d56d1e8353beb473c3f695583def4c6b2`. It contains seven members. Read the JSON first. Arrays are headerless in C order. `f64` denotes little-endian IEEE binary64 and `u8` one unsigned byte. All indices start at zero.

| Member | Dimensions | Meaning |
|---|---:|---|
| `metadata.json` | — | Order, grids, seeds, orientation, numerical checks, input and payload digests |
| `receipts.json` | 36 records | Original diagnostic, resource and match records for each fit |
| `nodes.f64` | 86,016 × 5 | Model x and y, projected radius in km, clockwise bearing from north in radians, positive area weight in km² |
| `truth.f64` | 12 × 86,016 | Natural log of analytic thickness in cm |
| `cell.u8` | 12 × 86,016 | Four times the radial bin plus the sector specified by the [design](PLAN.md) |
| `bands.u8` | 12 × 3 × 86,016 | Number of nested fitted median footprints containing the node |
| `controls.f64` | 12 × 3 × 18 × 4 × 5 | Within-grid index nearest the probability cutoff, native probability there, scalar `erfc` check, solved log median and probability at that median |

The twelve cases follow `single`, `fork`, `secondary` and `diffuse` with layouts 72437, 191411 and 333667 inside each. Treatments are `censored`, `capped` and `inspected`. The node axis concatenates the two original 2,048-point Sobol grids, eight 2,048-point lattices and eight 8,192-point lattices. Grid sizes and seeds are explicit in `metadata.json`. Each case uses the same nodes. Apply the chart axis conversion once, as in the [independent geometry check](../../../../../benchmarks/wrapped_angular/lattice/inputs.py).

For threshold index `k` in the ordered levels 0.5, 1, 8 and 32 cm, take `bands > k` for the estimate and `truth >= log(level)` for the target. Compute the weighted intersection over weighted union **on each grid**. Then subtract the matching comparator score. [Pairs](tables/pair_changes.csv) average consecutive shifts within a resolution. [Case means](tables/mean_changes.csv) average those pairs. [Group summaries](tables/cohort_changes.csv.gz) give each case equal weight. [Sensitivity](tables/sensitivity.csv) distinguishes changes of sign between shifts, pairs, resolutions and the original two-grid mean. [Cell contributions](tables/cell_cohorts.csv) use a separate whole-grid union for each treatment.

## What is independently checked

For a continuous strictly increasing fitted CDF, the median footprint at level `t` is equivalent to `F(log(t)) ≤ 0.5`. This holds for the positive-variance Gaussian mixtures used here. The checked old-probe quantiles were identical at all 4,096 points per unit, and all four decisions agreed. Every new grid passed the weight, angle and Jacobian checks. The independent Cartesian calculation differed from stored log thickness by at most `3.42e-13`.

The encoder required the complete native probability arrays and verified all per-grid closest indices before discarding nonessential values from the portable archive. The smallest distances to a decision boundary were `1.1260e-6` in probability and `8.5232e-7` in log thickness. Both exceed twice the `1e-9` sensitivity. At the [closest points](tables/cdf_controls.csv.gz), the largest scalar CDF discrepancy was below `2.23e-15` and the largest CDF residual at a direct median was below `1.87e-12`. The sensitivity is a perturbation check, without a floating-point error guarantee.

The [supplement](POSTCHECK.md) documents the original separate check on all raw CDFs, run with explicit digests. The portable reader pins the digests internally and runs the check from the masks and closest-point records after reducing the main tables. Both use integer sums of represented weights and exact rational fallback for ties. In a manufactured example the exact mean of two changes is zero while ordinary subtraction gives a mean of `−5.55e-17`. Separate artificial examples show that a distance test and a change in membership under displaced cutoffs can disagree. In the actual comparison, all 24 changes within `1e-12` of zero were exact individual-shift ties. No sign or boundary disagreement occurred among the [4,800 comparisons](guard/summary.json) under the three cutoff conventions. The largest absolute numerical difference was below `3.18e-16`.

**Scope of replay.** The masks suffice for every nominal score. Reproduction of the perturbation checks also relies on the archived nearest-probability records being genuine minima. The initial check used all probabilities. The portable archive verifies the nearest entries and their labels, but cannot establish that omitted probabilities are farther away merely from their hashes. It cannot evaluate a new threshold, recover posterior components or certify a continuous-area overlap. The empty [boundary](tables/boundary.csv) and [exception](guard/locations.csv) files retain their headers.

## Provenance

The [original design](ORIGINAL.md) predates the fresh predictions. The [editorial copy](PLAN.md) distinguishes this internal timing from public registration. The original comparisons were known, so this remains a retrospective diagnostic. The first input-only software check exposed a tuple versus list mismatch after JSON loading. The fix compared canonical bytes before any fit. The full eight shifts at each resolution ran. Before reading new results, the full inventory and two separate runs of the same scoring program had to match. The supplementary sign checks had their own pre-score specification.

[seal.json](seal.json) preserves the original 119-entry input and unit inventory, preflight, and source digests for both reductions. [Historical calculation records](tables/manifest.json) and [timings](tables/timing.csv) remain historical even in a new replay. Digests check agreement with those bytes. They cannot authenticate a date or a process by themselves.

| Record | SHA-256 |
|---|---|
| Original design | `61b1cfcbdc60e83128306ed52c282a2b65ddfa6fc0a8b1ec38b9465ace571c9c` |
| Twelve-file scoring list | `efca97f85ba820356e41e98021d69d762ea679acac81e2219dcce8da0ce807b2` |
| Complete pre-score inventory | `7c86ade50f683f0a286a9958b52d8de044b55ab6806a7729af33ee7c41a842f3` |
| Original score table list | `e657d7bc91fefaa51991ad777c53d226054854751d39bbb358d2c86819c9ba22` |
| Separate arithmetic source list | `c30a80823ec7416de229d5ed469c82cf2d9d43b9d0e561dad2b6ce0897d97506` |
| Separate arithmetic table list | `94cbb8cbc84801e952afc074b042b9354de72564125e08e85d90023e32d9a978` |

The reader checks six byte-identical numerical files in the [code directory](../../../../../benchmarks/wrapped_angular/lattice). They are `probability.py`, `networks.py`, `fields.py`, `overlap.py`, `summaries.py` and `arithmetic.py`. Public loaders and commands adapt the original workflow to the compact masks and the earlier released archives. Remaining historical script hashes identify the original implementations only. In particular, the earlier score hash in `manifest.json` describes the original comparison table. Public replay instead recomputes the two original scores from the masks and checks them against the published `resolution.csv` at its reporting precision.

## Optional probability regeneration

Use only for deliberate, costly reproduction on the [tested Linux stack](../../../../../requirements-tested.txt). The original 36 units together took 7,840 CPU seconds with peak resident memory about 1.04 GiB for the largest unit. Fresh output names and a verified copy of the public study are required. The [driver](../../../../../benchmarks/wrapped_angular/lattice/refit.py) isolates the engine at `8d94fc059fb97d7c1b5330801848731edc29dcab`. Its 51 Python files and the 14 driver and input files from `62614916ccabadd8184496d58992d95cf6b95d42` must match the recorded combined manifest `736120ff14ef618a298fb7ff7acdcc12a647beb54b190db27094387738bddccc`. The first step checks inputs and grids without fitting.

~~~bash
set -euo pipefail
code=benchmarks/wrapped_angular/lattice
cal=comparisons/wrapped-angular-covariance/calibration
work=$(mktemp -d)
mkdir "$work/engine" "$work/driver" "$work/units"
git --no-lazy-fetch --no-replace-objects archive 8d94fc059fb97d7c1b5330801848731edc29dcab -- 'src/*.py' |
    tar -xf - -C "$work/engine"
git --no-lazy-fetch --no-replace-objects archive 62614916ccabadd8184496d58992d95cf6b95d42 -- \
    benchmarks/__init__.py 'benchmarks/wrapped_angular/*.py' \
    "$cal/DESIGN.md" "$cal/design.json" "$cal/synthetic/inputs.npz" |
    tar -xf - -C "$work/driver"
run=(python -I -B "$code/refit.py" --engine "$work/engine" --driver "$work/driver")
"${run[@]}" --preflight
~~~

To repeat the first unit in the same Bash shell, run

~~~bash
"${run[@]}" --case single-72437-censored --output "$work/units"
~~~

For the full study repeat the second command once per **remaining** combination of shape, layout and treatment listed above, using the exact hyphenated format. `--help` lists all 36 names. Use one writer per unit. Keep failed or interrupted attempts separate. An incomplete directory has no standing as a result. Preserve verified outputs outside ephemeral storage between sessions. After all units have passed, the same shell can check and re-encode the masks.

~~~bash
"${run[@]}" --check-all "$work/units"
python -I -B "$code/pack.py" --units "$work/units" --calibration "$cal" --new "$work/reencoded.zip"
~~~

Each completion must contain all six exact comparison flags set to true, matching diagnostic values apart from elapsed times, and verified payload hashes. The checker separately verifies the old-probe bridge, probabilities, saved nearest checks, posterior weight digest and counts. [Encoding](../../../../../benchmarks/wrapped_angular/lattice/pack.py) verifies the full raw CDF hashes and regenerates the masks and closest controls against the original member digests. It reuses the archived grids, truth and historical receipts. This checks reproduction of the stored footprint decisions. No equality of execution times or independent recovery of the posterior follows. Compression can vary across environments. Keep and diagnose any numerical mismatch before treating a new calculation as a replication.
