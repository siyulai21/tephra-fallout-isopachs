# Reproduce or resume the volume challenges

The [original design](DESIGN.md) was fixed at [35e929d4](https://github.com/siyulai21/tephra-fallout-isopachs/tree/35e929d49fb807c4da333e32a4b7a7a0c4a82731). It defines 84 surveys and three model settings. A separate replay uses the [historical frozen surveys](../known-inputs/). These two studies use different fields, latitudes, numerical grids and score levels. Keep their results separate.

The following commands run from the root of a checkout with the referenced history, in the [tested Python environment](../../../requirements-tested.txt). They read the benchmark code from the checkout and the numerical model from an explicitly selected revision. Use a fresh scratch directory for a new experiment. The commands never require altering the checkout's branch or any real eruption packet.

## Model snapshots

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$PWD"
study="$root/comparisons/wrapped-angular-covariance/calibration"
umask 077
mkdir -p "$root/results/calibration"
work=$(mktemp -d "$root/results/calibration/reproduction.XXXXXXXX") || exit 1
printf 'Keep this private work path for recovery %s\n' "$work"
base="$work/base"
model="$work/model"
mkdir -p "$base" "$model"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- 'src/*.py' | tar -xf - -C "$base"
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab -- 'src/*.py' | tar -xf - -C "$model"
python -m benchmarks.wrapped_angular.calibration_snapshots base --root "$base"
python -m benchmarks.wrapped_angular.calibration_snapshots candidate --root "$model"
```

These setup commands create a new experiment. Save `work`, the model revisions, driver revision, runtime and worker assignments in the private study record. To continue an existing study, re-establish the recorded paths and check both extracted snapshots before reuse. Use owner-only local Linux storage that supports exclusive file creation, hard links and advisory directory locks (`flock`). Keep separate output roots for different experiments and avoid links in the paths.

The first snapshot is the original 29-case model. The second includes the [two candidate continuations](../transport-normalization/design.md). Every prospective mode, including local-direction, uses the same candidate-enabled revision. The historical volume replay uses the original revision for the baseline and the candidate-enabled revision for the two alternatives. Histories record the *requested* mode separately from the *effective* mode. Local-direction falls back to crosswind-polar where the training locations give zero local directional support.

The original per-fit signatures include the wrapped conditioner but omit the [core conditioning solver](../../../src/empirical_isopach/core/conditioning.py) it calls. The [additional snapshot check](../../../benchmarks/wrapped_angular/calibration_snapshots.py) compares the full set of 51 Python files in each source tree. It hashes lines containing each file's SHA-256 digest, two spaces, its archive-relative path and a newline, ordered by path. The reference trees used for the runs matched every Python file in the two Git revisions when checked during the prospective experiment. The extra check was added after the first 30 prospective fits, with no change to the model or stored receipts. This review cannot retroactively establish which file contents were loaded in a past process. Keep the two extracted trees unchanged.

## Prospective trials

```sh
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_trial \
    --output "$work/prospective" --inputs "$study/synthetic/inputs.npz"
)
```

The [runner](../../../benchmarks/wrapped_angular/calibration_trial.py) processes one fit at a time. This is the longest experiment. Use `--arms inspected` or `--modes local-direction` to run a subset. Give each worker a private output folder and disjoint assignments. Use the same model and environment. The guarded commands can share a matching engine registration, but two jobs for the same identity can still waste work across folders. Join the results below. Omit `--inputs` for an exact, byte-for-byte regeneration check on the current platform before fitting.

To recover selected surveys in a private output folder, use names from the `surveys` object in [the frozen design](design.json), for example `--surveys fork-72437-random diffuse-333667-random`. This filter selects complete surveys in the original order within their arms. The runner rejects names outside the selected arms. All study inputs are still validated, and the scoring step still requires all 252 fits.

The [portable inputs](synthetic/inputs.npz) store the 84 survey arrays, spatial nodes and weights used by the experiment. They match the original [design hashes](design.json). The [reader](../../../benchmarks/wrapped_angular/calibration_inputs.py) verifies those hashes and regenerates the experiment numerically, allowing small platform differences only on the latter comparison. The primary spatial diagnostics use both fixed Sobol grids. The later [numerical study](resolution/PLAN.md) preserves the original design.

## Historical replay

```sh
(
  cd "$base" || exit 1
  export PYTHONPATH="$base:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots base
  python -m benchmarks.wrapped_angular.calibration_replay \
    --output "$work/historical" --modes local-direction
  python -m benchmarks.wrapped_angular.calibration_footprints \
    --output "$work/historical" --modes local-direction
)
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_replay \
    --output "$work/historical" --modes normalized-transport tapered-advection --repeat-screen
  python -m benchmarks.wrapped_angular.calibration_footprints \
    --output "$work/historical" --modes normalized-transport tapered-advection
)
```

The [volume replay](../../../benchmarks/wrapped_angular/calibration_replay.py) checks the [reconstructed surveys and reference fields](historical/REFERENCE.md) before scoring. The `--repeat-screen` flag additionally reproduces the original [short calculation](../../../benchmarks/wrapped_angular/known.py) using the local-direction setting of the candidate-enabled engine. It is separate from every production calculation. The [footprint replay](../../../benchmarks/wrapped_angular/calibration_footprints.py) refits the same historical networks and solves for the marginal log-thickness quantiles on the archived grids.

## Restart and verify

**First check for active writers and earlier results in every authorized location.** Confirm the same revisions, runtime, inputs and study assignment. Preserve the worker tree. Do not extract a model or copy inputs over a previous attempt.

Each [fit receipt](../../../benchmarks/wrapped_angular/calibration_runs.py) records the survey and model identity, observation counts, fit diagnostics, integration checks and coherent draw summaries. A receipt is written after its arrays. The runner skips a completed fit only when the input and array hashes match. Changes to the numerical modules, key runtime versions, or observation arrays need separate output folders. Use the command drivers above. The original low-level writer is part of a recorded software fingerprint and by itself can replace a lone array. The [storage layer](../../../benchmarks/wrapped_angular/calibration_storage.py) gives it a separate staging directory. The volume and historical map commands claim the final array name **before** estimation and install the completed receipt only after checking the copied array. The engine registration is installed exclusively. The runner can reuse a matching completed pair. A successful runner exit alone does not certify the full numerical checks.

| State after a stop | Next action |
|---|---|
| Neither file | Confirm no other worker has the assignment. The identity is available for the same frozen trial. |
| Array only, including a zero-byte file | Treat as active or interrupted. Never replace it. After confirming the stop, rerun the missing task in a separate private worker folder. |
| Both files | Check the identity, raw bytes and diagnostics. Preserve warnings. A matching pair can be skipped on a retry in a quiet folder. |
| Receipt alone, conflict, linked file, damaged pair or different runtime | Stop using the affected location. Preserve the evidence, reconcile the editions and recover from a verified copy or a fresh calculation. |
| `.INCOMPLETE` at the root | Reject the whole attempted installation even if every expected file appears to be present. Start in a fresh location. |

For prospective trials, gather verified pairs from quiet workers into a new directory. A stopped process may also have left staging directories or extra hard links. Leave them in place. Use the joined directory for the private transfer and any subsequent scoring. For the historical example the prospective joiner does not apply. If a mode has a stranded array, repeat that mode's volume and map commands in fresh scratch. Run the remaining modes there from their respective snapshots before packaging. Use `--repeat-screen` once per new historical experiment. Reuse an existing screen only after verification. The command refuses to replace it.

These checks address interruptions between steps on a trusted local filesystem. They cannot establish worker liveness, guard against hostile directory changes or guarantee storage survival after a power loss. The [manufactured interruptions](../../../tests/test_calibration_storage.py) exercise registration, overlapping fits, incomplete arrays and publication failures.

Use the [checkpoint reader](../../../benchmarks/wrapped_angular/calibration_checkpoint.py) during a prospective run or after a restart. It checks the frozen trial inputs, expected numerical code, consistency of the software versions, saved array hashes and numerical decisions. It reports counts by arm and model without calculating accuracy against the truth. An array with no receipt can be in flight or interrupted. A numerical warning is a completed provisional fit. Keep warnings for the paired analysis. The optional `--complete` flag requires all 252 fits to be present.

```sh
python -m benchmarks.wrapped_angular.calibration_checkpoint --run "$work/prospective"
```

For one identity in a **quiet** joined directory, add `--next` to the checkpoint command. It checks the roster first and prints one set of runner filters for a missing receipt **and** missing array. It never reserves or starts work. The status table cannot detect a worker between checks or one that has yet to write an array. Check all other work locations and coordinate ownership separately. An existing empty directory yields the first identity. A missing directory fails without creating it. A stranded array needs a separate decision after checking for a live writer. The completed gate remains `--complete`.

The prospective trial, checkpoint, join, private transfer and score-table command lines withhold Python diagnostics that could print raw predictions. Keep all logs private, including output from native libraries. Preserve rejected inputs. Diagnose a reported failure class using the [manufactured controls](../../../tests/test_calibration_handoff.py) and the [CLI checks](../../../tests/test_calibration_private_cli.py). Direct Python verification functions retain full diagnostics for those controls. Avoid calling them interactively on an unfinished experiment.

Separate workers can also write to private directories. To gather disjoint or interrupted runs, use the [checkpoint joiner](../../../benchmarks/wrapped_angular/calibration_join.py) with a separate destination. It checks the model, runtime and completed fits before copying. It ignores arrays without a receipt and refuses differing versions of a completed fit. All input files remain unchanged. Run the same command again to include new completions. Use `--complete` for the last pass, then use the combined folder in the archive commands.

```sh
python -m benchmarks.wrapped_angular.calibration_join \
  --inputs "$work/worker-a" "$work/worker-b" --output "$work/prospective"
```

To transfer a verified subset to another trusted environment, follow the [private offline handoff](HANDOFF.md). Keep unfinished forecasts private and refrain from scoring until the complete check passes.

After all fits finish and the source folders are quiet, use a **new** archive directory. Set `--release` explicitly with `calibration_summary --bundle`. The default path is available only for verification. The prospective destination may already contain the exact `inputs.npz` alone. The historical map pass expects the matching verified volume package and adds new files. If selecting a subset of historical modes, supply distinct names in the same order for packaging and verification. Each publisher locks the destination while checking its contents and creating the incomplete marker. Keep the release closed to other readers or writers during installation. On failure preserve it and choose another path for a full new attempt.

A complete publication and its [replay checks](../../../benchmarks/wrapped_angular/calibration_receipts.py) use the following commands. Copying the exact inputs before summarizing also works on a platform with small differences in mathematical-library rounding.

```sh
mkdir -p "$work/archive"
mkdir "$work/archive/synthetic" || exit 1
cp "$study/synthetic/inputs.npz" "$work/archive/synthetic/" || exit 1
python -m benchmarks.wrapped_angular.calibration_summary \
  --release "$work/archive/synthetic" --bundle "$work/prospective"
python -m benchmarks.wrapped_angular.calibration_checkpoint \
  --release "$work/archive/synthetic" --complete
python -m benchmarks.wrapped_angular.calibration_summary \
  --release "$work/archive/synthetic" --verify
python -m benchmarks.wrapped_angular.calibration_replay \
  --output "$work/historical" --bundle "$work/archive/historical"
python -m benchmarks.wrapped_angular.calibration_footprints \
  --output "$work/historical" --bundle "$work/archive/historical"
python -m benchmarks.wrapped_angular.calibration_footprints \
  --output "$work/archive/historical" --verify
```

The historical footprint check includes the historical volume check. Both studies rebuild the final quantiles from the two archived populations, check the recorded refinement decisions, and recompute the tables. A replay checks saved predictions and numerical decisions. A fresh fit is needed to reproduce the original likelihood or regenerate the spatial integrations. Differences in eigensolvers, floating-point libraries or versions can affect conditional draws in a fresh calculation.

The [prospective summary](../../../benchmarks/wrapped_angular/calibration_summary.py) retains all paired contrasts and separately reports pairs for which both fits passed the numerical requirements. The integral of the pointwise median map remains the primary point estimate. As an exploratory diagnostic, both studies also record absolute log error of the median of the coherent volume draws. The two medians have different targets and need not coincide.

## Conditional simulation precision

Only after the prospective archive and score tables are complete, run the [supplemental check](monte-carlo/PROSPECTIVE.md). It revalidates every receipt before reading scores, retains the registered comparisons, and propagates conditional Monte Carlo limits through them. The [driver](../../../benchmarks/wrapped_angular/calibration_prospective_precision.py) writes to a separate directory.

The 95% simultaneous guarantee conditions on the fitted laws and integration grids. It covers all five possible draw budgets jointly and therefore applies to the selected results over repetitions of the stopping procedure. It does not promise 95% conditional coverage given a particular observed stopping budget or pattern of warnings. The [fixed fitter](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/fitting.py) returns the regional field without a separate source excess. A zero source refinement in the record is a consistency check on that implementation.

The calculation treats the random inputs for one survey and fitted model at one budget as independent. It allows shared seeds across surveys, models and budgets. Each field's volume is a fixed function of its selected mixture component and coefficients. The [integrator](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/integrate.py) processes 256 grid locations per batch, reduced to 64 at 65,536 draws per population. The number of fields processed together also varies by covariance group. These choices give the same mathematical integral on a fixed grid. Rounding differences from batch size, cumulative weights or linear algebra fall outside the sampling guarantee.

```sh
python -m benchmarks.wrapped_angular.calibration_prospective_precision \
  --release "$work/archive/synthetic" --output "$work/archive/numerical-limits"
python -m benchmarks.wrapped_angular.calibration_prospective_precision \
  --release "$work/archive/synthetic" --output "$work/archive/numerical-limits" --verify
```
