# Replaying the Calbuco event comparison

[Design](PLAN.md) · [Independent likelihood checks](CONTROLS.md) · [Derivation of signed readings](../) · [Preservation alternatives](../ledger/)

**Contains data supplied by UKRI.** [Sources, attribution and access](../sources/). This study has six fixed cases. The checks apply to the regional model. The accepted catalogue retains the older numerical survey.

## Start from the completed cases

For the [six released summaries](README.md) start with `python -IS benchmarks/calbuco_signed_results.py`. Check the hashes of the six independent results, the 8192 completions per case, the historical reference, 30 rings, 60 station predictions, 120 other diagnostics, eight directed contrasts and one interaction. This reads the saved diagnostics, without recomputing the latent solutions. To inspect a fresh reduction, pass `--write-new NEW_DIRECTORY`. To check the original fit identity in a matching scientific environment use the following.

~~~sh
python -m benchmarks.wrapped_angular.calbuco_qualifier_fits --output comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/fits --verify
~~~

For the [two-site follow-up](pair/PLAN.md) inspect the register, any open review and available results before starting work. Use the [fixed pair program](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c73b2991a01f849b2748e08c1bc66185d12faa48). OO, UU and historical-OO reuse signed, extra and inherited respectively. Their verified names carry through. There are eight other calculations at power 12. The historical point replay uses the signed pair’s input order and checks equality to the archived data under canonical sorting. The following starts a fresh recovery directory and checks the reusable cases. Use it only after checking that a run is needed.

~~~sh
out=results/calbuco-pair-replay
mkdir "$out"
base=comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/fits
cp "$base"/signed-p12.json "$base"/extra-p12.json "$base"/inherited-p12.json "$out"/
pair=benchmarks.wrapped_angular.calbuco_pair
python -m "$pair" --preflight
python -m "$pair" --output "$out" --verify --case OO --case UU --case historical-OO
~~~

Select one missing unit with `--output "$out" --run --case historical-PP`, for example. Check it separately with `--verify`. After the full power-12 set passes, collect the union of required power-13 cases from the design. Supply each with `--power 13 --case NAME`. Save the exact command and result digests. The power-12 set alone cannot settle the paired comparison.

## Choose the check

Start at the repository root with the [fixed programs](https://github.com/siyulai21/tephra-fallout-isopachs/tree/eeca15a8f34c62d2734b0b65a08aab02f477b0bc) or a release containing those exact programs and engine. [Input construction](../../../../../benchmarks/wrapped_angular/calbuco_qualifiers.py) restores the signs using station identifiers. [The driver](../../../../../benchmarks/wrapped_angular/calbuco_qualifier_fits.py) checks both reported and fitted event arrays. The reference uses CPython 3.12.14, NumPy 2.4.6, SciPy 1.18.1, pyproj 3.8.0 and PROJ 9.8.1. It records the loaded versions. Arithmetic may vary with environment. Use the controls below before interpreting differences.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -IS benchmarks/calbuco_thresholds.py
python -m benchmarks.wrapped_angular.calbuco_qualifier_fits --preflight
python -m benchmarks.wrapped_angular.calbuco_qualifier_audit
python -m pytest -q tests/test_calbuco_qualifiers.py tests/test_calbuco_event_controls.py
~~~

These checks require no private result. For an independent source check add `--workbooks DIR` to the first two programs with the [authorized external files](../sources/). Default checks start from the published feed comparison. Preflight verifies the input digests and recovered inequalities, all six case counts, resolved continuation and numerical equivalences under the public minimum rule. It does not fit a model. The published upper and lower values are bounds on an observation in this experiment. The thickness of the underlying median surface need not satisfy each bound.

## One completed case at a time

Check for prior work and recoverable results first. In a fresh calculation, choose a new ignored directory and fit the control first. The example below assumes a shell at the repository root.

~~~sh
out=results/calbuco-qualifiers-replay
driver=benchmarks.wrapped_angular.calbuco_qualifier_fits
python -m "$driver" --output "$out" --run --case inherited
python -m "$driver" --output "$out" --verify --case inherited
~~~

Require the three reference volumes and 11 site medians to match within the [specified tolerance](PLAN.md). All six last exceedance distances must agree exactly. Then continue with `signed`, `upper`, `lower`, `extra` and `extra-public`. A session with enough compute can use

~~~sh
python -m "$driver" --output "$out" --run
python -m "$driver" --output "$out" --verify
~~~

`--run` reuses a result only after checking its hash, full identity and recorded success flag. `--verify` does no fitting and reports missing cases. Each solution verifies exact readings and every lower and upper event endpoint across **all** completions. The generated input bytes have a stable hash. Reconstruct them by calling `scenarios()` on the fixed program. The earlier 207-point fit with two 1 cm readings, the [183-site sensitivity](../ledger/) and the [204-record compiler test](../compiler/) have different evidence.

If needed, repeat both endpoints of a priority contrast with `--power 13`. Omission of `--power` means 12. The power changes the number of completions per scramble. The numerical quadrature for the maps stays fixed. The [regional checks](../../../../../src/empirical_isopach/models/wrapped_angular/report.py) include screening retention, EP residual, effective sample fraction and agreement between two scrambles. They cannot certify an undersampled geographic sector. Stations outside the original 205 can also alter the survey prior even if its named continuation stays unchanged.

## When a session ends

Keep each completed `CASE-pPOWER.json` with the full program revision, path, independent SHA-256 and verification output in authorized storage. A file's internal checksum detects accidental changes and cannot authenticate its source. Transfer only finished results. Where no authorized storage is available, record which cases must be recomputed. A failed gate is a finding. Preserve failed output, rerun in a new directory after identifying the cause, and retain both identities. There is no within-case recovery. A hard interruption can leave an incomplete temporary file. Check for an active owner before resuming work. Always report which cases were available and which were missing.
