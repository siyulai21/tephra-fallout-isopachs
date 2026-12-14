# Replaying the unscreened comparison

[Registered choices](PLAN.md) · [Findings](README.md) · [Averaging assumptions](../AVERAGES.md) · [Source assessment](../SOURCES.md)

This diagnostic reuses one historical Campanian fold. The offline replay reads the completed study archive, verifies its identities and inverts the paired uncertainties. It never reads the field trial workspace. No external service, new production fit or synthetic score table is needed. Use the project environment and run from the repository root.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=comparisons/wrapped-angular-covariance/calibration/kostenki/unscreened
python -m pytest -q tests/test_calibration_kostenki_unscreened_*.py
python -m benchmarks.wrapped_angular.calibration_kostenki_unscreened_report \
  --output "$out" --verify
~~~

## Evidence

* [fit.json](fit.json) records source and survey hashes, fixed test and training roles, code and runtime identities, cumulative probability diagnostics, underflows, simulation digests, counts and warnings. The source and fold fields include the other test rows to protect historical order. None enters the conditional training likelihood.
* [groups.csv](groups.csv) records every covariance group, including unsampled groups, with the ordering of event row IDs and checks against direct Gaussian solves. `point_error` and `marginal_error` are maximum absolute log discrepancies. The point and independent-event control comparisons use both absolute and relative tolerances in log units. Only the joint event enters the target probability.
* [moments.npz](moments.npz) stores 256 consecutive blocks of 4,096 paired bins. `denominator` and `numerator` are the block contributions to $B$ and $A$ in the [paired test](PLAN.md). The within-pair squared differences sum as `constant - 2*t*cross + t*t*square`. The last coefficient and denominator are shared across four columns in the order of [comparisons.csv](comparisons.csv). A separate `counts` matrix lists sampled label counts in 256 groups of 882 shapes each. Zeros describe this finite sample and by themselves do not establish zero posterior probability.
* [comparisons.csv](comparisons.csv) gives the four unadjusted paired limits, separate decision intervals for $P$ and $Q$, and opposite-endpoint differences. All probabilities here use a 0–1 scale. [decisions.csv](decisions.csv) records the strict decisions and the analytical single-bed propagation to 1.35 cm. [planning.csv](planning.csv) recomputes the hypothetical sample-size cases. [receipt.json](receipt.json) binds all these files and the inversion diagnostics.

The [archive](../../../../../benchmarks/wrapped_angular/calibration_kostenki_unscreened_archive.py) authenticates both historical preflights. The [Gaussian update](../../../../../benchmarks/wrapped_angular/calibration_kostenki_unscreened_gaussian.py) calculates the ordering and conditional moment controls for every native label. The [sampler](../../../../../benchmarks/wrapped_angular/calibration_kostenki_unscreened_sampling.py) calls the [tilted Gaussian algorithm](../../../../../benchmarks/wrapped_angular/calibration_tilt.py) and the [completion check](../../../../../benchmarks/wrapped_angular/calibration_marginal_gaussian.py). The [precision module](../../../../../benchmarks/wrapped_angular/calibration_kostenki_unscreened_precision.py) uses the [paired moment aggregation](../../../../../benchmarks/wrapped_angular/calibration_marginal_ratio.py) with this study's separate slopes and family size. The [report](../../../../../benchmarks/wrapped_angular/calibration_kostenki_unscreened_report.py) applies the comparison rules.

## Rebuild individual draws

Recreate the two source trees and historical input directory using [the earlier walkthrough](../REPLAY.md#regenerate-the-single-historical-fit) through the end of its preflight loop. Keep the exports, variables and temporary directories in the same shell. Use a new location for every attempt. Run the following in place of any new production fit.

~~~bash
out="$root/comparisons/wrapped-angular-covariance/calibration/kostenki/unscreened"
(
  cd "$work/$prod"
  export PYTHONPATH="$PWD:$root"
  python -m pytest --import-mode=importlib -q \
    "$root"/tests/test_calibration_kostenki_unscreened_{archive,precision,gaussian,sampling,report}.py
  python -m benchmarks.wrapped_angular.calibration_kostenki_unscreened_archive \
    --root "$work/input" --preflight "$work/preflight" --output "$work/unscreened-fit"
  python -m benchmarks.wrapped_angular.calibration_kostenki_unscreened_report \
    --bundle "$work/unscreened-fit" --output "$work/unscreened"
  python -m benchmarks.wrapped_angular.calibration_kostenki_unscreened_report \
    --output "$work/unscreened" --verify
)
for name in groups comparisons planning decisions; do
  cmp "$out/$name.csv" "$work/unscreened/$name.csv"
done
python - "$out" "$work/unscreened" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
a, b = map(Path, sys.argv[1:])
for key in ("study", "fold", "simulation", "counts", "engine"):
    assert json.loads((a/"fit.json").read_text())[key] == json.loads((b/"fit.json").read_text())[key]
with np.load(a/"moments.npz", allow_pickle=False) as x, np.load(b/"moments.npz", allow_pickle=False) as y:
    assert set(x.files) == set(y.files)
    for name in x.files:
        np.testing.assert_array_equal(x[name], y[name])
PY
~~~

Use the original numerical versions and thread counts for byte and array identity. The full computation requires extended precision for a separate check of the cumulative proposal. CPU times can change on identical numerical runs. Reproducing the grouped moments alone tests the comparison arithmetic. Rebuilding the fixed random streams and matching the ordered draw digests also checks the sampled labels, ratios and conditional estimates.
