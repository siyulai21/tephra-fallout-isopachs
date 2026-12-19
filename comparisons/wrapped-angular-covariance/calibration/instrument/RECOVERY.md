# Recover the one-metre saturation experiment

The [design](PLAN.md) asks what changes when an instrument reports `≥100 cm` and the model is given this event instead of an exact value at the threshold. All four test fields and three station layouts are artificial. The original comparison motivated this follow-up. It is a development study. It cannot show that a partial exposure, eroded bed or lower-only field note follows the law of a device with a known ceiling.

## What must travel together?

Check the shared study and pending reviews for an existing verified release **before** planning a new run. The original [experimental statement](https://github.com/siyulai21/tephra-fallout-isopachs/blob/501c644047021443f1e52c56854b40aa3124fadd/comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md) describes what was known at registration. It cannot tell a later reader which calculations have finished.

| Component | Controlling edition |
|---|---|
| Plan | `501c644047021443f1e52c56854b40aa3124fadd` |
| [Unchanged driver](../../../../benchmarks/wrapped_angular/calibration_instrument.py) and [mixed observation tests](../../../../tests/test_calibration_instrument.py) | `62614916ccabadd8184496d58992d95cf6b95d42`, driver SHA-256 `de0ce3dc3a8527fd95d408fc0c6d72e6cd689881c9697d8998c9617b32ea0744` |
| [Model snapshot](../RUNS.md#model-snapshots) for **regenerating** the fits | `8d94fc059fb97d7c1b5330801848731edc29dcab` with all 51 Python files |
| [Synthetic inputs](../synthetic/inputs.npz), design and score definitions | [Original archive replay](../synthetic/REPLAY.md), input SHA-256 `a236615859840c4bba53db4d578ad71bf5eb57e8f7ed16b99ec5e71969008339` |
| [The reference archive](../synthetic/local-direction.zip) with the point comparison | `6add83f5e15eac4c4ad7f8fbd1d8825d10d63cbd`, archive SHA-256 `96e4ab8800b41f0c1484341db45d9974b9d766dc14a7ea2f657f3f4971037b30` |

The driver revision lacks the separately released reference ZIP. Use a trusted edition containing the combined study. The ceiling applies to the noisy log reading. The generator rounded this reading to ten decimals before comparing with the unrounded log threshold. The [additional replay](../../../../benchmarks/wrapped_angular/calibration_instrument_replay.py) confirms the same classifications from the unrounded noisy values. It checks 96 observations at fixed coordinates, the 0.2 cm low limits and all high event masks. Changing any hidden high reading while preserving its threshold status must leave the fitted inputs unchanged.

## Verify the published comparison

For this [completed release](README.md), the full checkout supplies both archives, the reference inputs and all replay code. No model extraction, fit or history traversal is required for these commands. From its root in the project environment run

~~~bash
set -eu
folder=comparisons/wrapped-angular-covariance/calibration/instrument
packet="$folder/instrument.zip"
saved_digest=2b96698f95f4ce7e016fc21d2004cb52a7106e041b207fc621368d675dd945ab
python -m benchmarks.wrapped_angular.calibration_instrument_replay "$packet" --expected "$saved_digest"
python -m benchmarks.wrapped_angular.calibration_instrument_scores --verify
python -m pytest -q tests/test_instrument_scores.py
~~~

Expect 84 reference and 13 supplemental fits, followed by 36 units, 24 pairs, 52 summaries, 72 strict count records and 36 resolution rows. The archive SHA-256 is `ce674c0e104dc388ed6b6b2b7ee27edcc07153c1a42818f60991474b67b22982`. The separate inventory digest verifies its 27 **members** without depending on ZIP packaging. A fit ending in `-capped` inside this supplemental archive is an **event**. The same name inside the earlier reference archive identifies a **point**. The additional `control` repeats one point fit through the event pipeline. Its three integrals, all final quantiles, probe logs and coherent draws agree exactly with the original.

To inspect a fresh reduction and reproduce the [plot](figure.png) from the verified tables, use an empty temporary location.

~~~bash
out=$(mktemp -d)
python -m benchmarks.wrapped_angular.calibration_instrument_scores --write-new "$out/tables"
MPLBACKEND=Agg python -m benchmarks.wrapped_angular.calibration_instrument_plot "$out/figure.png"
~~~

The [score reader](../../../../benchmarks/wrapped_angular/calibration_instrument_scores.py) checks both inventories before evaluating. Stored CSVs retain twelve significant digits. The reader checks identities, integers and row order exactly and floating results to `1e−10` absolute or `1e−9` relative. It uses the registered point and interval definitions. `map_q25_km3` and `map_q75_km3` integrate pointwise thickness quartiles. The `draw_` entries use whole-field volumes. `coverage95` is spatial coverage within the true 0.5 cm footprint. `covered` indicates inclusion of the true **volume**.

An independent reduction read the archives without importing the model or scoring modules. It checked identities, the mixed-event masks, both spatial scrambles, complete draw histories as recorded, final interval decisions and numerical qualifications. All 1,836 compared unit fields agreed within $5\times10^{-10}$ absolute after table rounding. Rebuilding one ten-decimal noisy reading at a rounding midpoint differed in the last place. Both threshold decisions and the original ordered survey digests agreed. The [portable check](../../../../benchmarks/wrapped_angular/instrument_audit.py) reproduces the main calculations independently from two tables using only the standard library. Neither procedure can recover absent earlier draws, fitted coefficients or the provenance of bytes before the inventory was recorded.

## Check an existing calculation

Use the project environment from the root of the combined checkout. Set `packet` to the available instrument directory or its ZIP. No model extraction or new fit is needed to replay. Check the origin and stage of work before opening anything. In particular, a worker between cases can still be active.

~~~sh
python -m pytest -q tests/test_calibration_instrument.py tests/test_instrument_replay.py
python -m benchmarks.wrapped_angular.calibration_instrument_replay "$packet"
~~~

A complete set has one engine record and a JSON and an NPZ per unit. The roster requires a point control and 12 new event fits. The reference ZIP holds 84 fits, including the 24 paired comparators. Verify all before scoring. Preserve every numerical warning and compare all pairs and passing pairs separately.

The original driver's `--verify` alone checks identity, array SHA-256, prediction grid shape and a draw summary for each unit. A changed draw quantile in the JSON can pass that check. The additional reader verifies the full quantile history's internal consistency, recomputes final quantiles from the draws in each population and pooled, checks numerical decisions, map ordering, event and completion records, and tests the point control against the archived fit. The original control tolerances apply. It cannot reconstruct earlier draws, every completed observation or a map integral from the final arrays. An internally plausible alteration may survive.

Keep the **inventory SHA-256** in a trusted independent record with the tested code revision, scope and time. It covers the concatenation, in filename order, of each file's lowercase SHA-256, two spaces, its filename and LF. It includes all the JSONs as well as the arrays. Use `--expected "$saved_digest"` to check it on a later replay. A newly computed digest records present bytes. It cannot authenticate earlier handling. Preserve the bytes themselves wherever authorized.

## Regenerate one bounded unit

Only for a deliberate regeneration or genuinely missing results. Use the [tested environment](../../../../requirements-tested.txt). The frozen engine record also fixes Python and the versions of NumPy, SciPy and pyproj. If the runtime differs, use the original archive for replay and design a separate reproduction comparison before interpreting a refit.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root="$PWD"
work=$(mktemp -d)
model="$work/engine"
packet="$work/units"
mkdir "$model"
git --no-lazy-fetch --no-replace-objects archive 8d94fc059fb97d7c1b5330801848731edc29dcab -- 'src/*.py' |
    tar -xf - -C "$model"
(
  cd "$model"
  export PYTHONPATH="$model:$root"
  python -B -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -B -m benchmarks.wrapped_angular.calibration_instrument_replay --preflight
)
~~~

This checks the loaded engine and runtime and lists the control and all 12 event surveys without fitting. Verify resources and the target, then select a single unit in the same shell. The point replay comes first. Allow adequate time for it. Never depend on the temporary folder surviving across sessions.

~~~bash
unit=control
(
  cd "$model"
  export PYTHONPATH="$model:$root"
  python -B -m benchmarks.wrapped_angular.calibration_instrument --output "$packet" --only "$unit"
)
python -m benchmarks.wrapped_angular.calibration_instrument_replay "$packet" --progress
~~~

Record the complete unit files and digest at each stop. For a new session restore the previous `packet` directory from trusted storage and repeat the model check. Check the saved inventory using `--progress --expected "$saved_digest"` **before** adding the next missing name. Never run simultaneous writers in one directory. Progress checks require complete pairs and a verified control before any event fit. An orphan array, an unknown file or incomplete write stops the check. Keep that attempt separate, inspect any live processes, and recover verified pairs in a fresh directory. [Interruption procedure](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/CONTINUITY.md)

Omit `--progress` before interpreting or scoring. Compare the implemented reporting policies. The set of components selected by the numerical screen can also change when exact values become events. Numerical checks refer to the selected calculation. A claim about exact posterior behavior requires additional controls on omitted components and integration error.
