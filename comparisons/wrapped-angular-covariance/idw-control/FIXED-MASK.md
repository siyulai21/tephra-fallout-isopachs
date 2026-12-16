# Mount St. Helens 1980 under the same geographic holdouts

[Protocol](HELENS-PROTOCOL.md) · [Earlier two releases](HELENS.md) · [Designs](helens-fixed/designs.csv) · [Folds](helens-fixed/folds.csv) · [Station pairs](helens-fixed/pairs.csv) · [Shared targets and field uncertainty](HELENS-TARGETS.md) · [Checks](helens-fixed/numerics.csv) · [Receipt](helens-fixed/receipt.json)

**Including the new records worsens typical relative error in the remote eastern deposit under the point policy.** The result is concentrated in one geographic fold. The median errors and the full predictive distributions give different assessments of the change.

The original 180-measurement archive and revised 206-site archive use different training masks. Their geographic scores alone cannot tell us what the added records changed. We inspected both archives, [fixed the question and procedure](https://github.com/siyulai21/tephra-fallout-isopachs/commit/73685883c9f61c6c943c158711b0a3d685dab78b) and then carried out the following exploratory intervention. Use each **revised** train/test split, including buffer exclusions, twice. Train first on the eligible original measurements only. In the paired fit also include every eligible addition, up to 20 reported minima used as point observations and six intervals used as intervals. Keep all test targets and scoring rules identical. “Legacy” below refers to the reduced training arm of this test. Its predictions differ from those archived with the original 180-station masks.

## What changed

All 16 fits pass the registered numerical checks. All 464 paired events are finite. We score the 412 appearances of measured thickness only. There are 180 distinct stations encoded as measurements, each tested geographically and by quadrant, and 52 of them also tested distally. The 40 appearances of minima and 12 of intervals have forecasts but no measured-error target. All means first weight measurements equally within a fold and then weight the scored folds equally within each design.

| Test | Folds | Measured | Bed absolute log error, legacy → revised | Change | Mean log ratio, legacy → revised | Mean absolute cm error, legacy → revised |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic | 4 | 180 | 1.766 → 2.144 | +0.378 | −1.295 → −1.655 | 1.768 → 1.803 |
| Quadrants | 3 | 180 | 3.825 → 2.976 | −0.849 | −3.575 → −2.872 | 1.325 → 1.206 |
| Distal | 1 | 52 | 1.876 → 3.541 | +1.665 | −1.339 → −3.404 | 0.294 → 0.339 |

| Test | Median below half (%) | Median above twice (%) | Mean negative log score | Primary median absolute log error |
| --- | ---: | ---: | ---: | ---: |
| Geographic | 51.2 → 57.4 | 14.1 → 13.3 | 2.561 → 2.500 | 1.853 → 2.225 |
| Quadrants | 83.4 → 87.1 | 11.5 → 4.1 | 3.585 → 3.012 | 3.816 → 3.098 |
| Distal | 65.4 → 92.3 | 15.4 → 1.9 | 4.798 → 4.291 | 1.878 → 3.626 |

For a reported measurement `z` in cm and predicted bed median `p`, the primary loss is `|ln(p/z)|`. The signed log ratio is negative for underprediction. The twofold thresholds are strict. Negative log score uses the full bed predictive density of the measured log thickness, with smaller values preferred. It improves in aggregate even where median predictions deteriorate. That discrepancy warrants inspecting predictive spread. It provides no general guarantee of calibration. The last column instead compares a latent primary-deposit median with the same measured thickness as a diagnostic. [Designs](helens-fixed/designs.csv) and [folds](helens-fixed/folds.csv) supply all corresponding signed log ratios, cm errors, twofold fractions and contrasts. Every change is revised minus legacy. The complete-passing and all-finite views coincide in this test.

### Where the change occurs

| Split | Measured trainees retained | Minima added | Intervals added | Measured targets | Legacy error | Revised error | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic 0 | 151 | 1 | 3 | 29 | 3.541 | 3.187 | −0.353 |
| Geographic 1 | 132 | 19 | 3 | 48 | 0.569 | 0.617 | +0.048 |
| Geographic 2 | 129 | 20 | 6 | 51 | 1.195 | 1.204 | +0.010 |
| Geographic 3 | 128 | 20 | 6 | 52 | 1.759 | 3.568 | +1.809 |
| Quadrants 0 | 8 | 4 | 0 | 169 | 3.364 | 3.207 | −0.157 |
| Quadrants 1 | 167 | 20 | 6 | 9 | 1.693 | 3.073 | +1.381 |
| Quadrants 3 | 178 | 10 | 6 | 2 | 6.419 | 2.649 | −3.770 |
| Distal 0 | 128 | 20 | 6 | 52 | 1.876 | 3.541 | +1.665 |

The following station-level observations help interpret the registered contrast. Geographic fold 3 deteriorates at 49 of its 52 measurements. The number of bed medians below half rises from 34 to 49. That fold accounts for more than the entire net increase in geographic mean error as other changes partially offset it. The distal test deteriorates at 47 measurements and its count below half rises from 34 to 48. **These two tests share 51 of 52 measured targets.** The one remaining target is JD1 in geographic fold 3 and JD21 distally. Both tests tell us largely about the same remote extrapolation. The [release diagnosis](HELENS.md) shows how far the Montana lobe lies from the nearest training stations. The [Montana loading audit](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) documents a shared calibration among some of those estimates. Station scores describe errors against the archived targets, which include estimated depths and can have correlated uncertainties.

The favorable quadrant contrast is sensitive to weighting. The large improvement on the two towns in fold 3, Morton and Mossyrock, carries the same fold weight as the 169 measurements in fold 0. Both towns remain below half, and fold 0 still has 160 medians below half of the reading. Weighting all measurements equally within each design as a descriptive check gives quadrant error 3.314 → 3.194 and geographic error 1.569 → 2.050. The original equal-fold result remains the stated comparison.

These are effects of adding the eligible records **together** in a fixed software experiment. The changes include count, geometry, fitted parameters and evidence under the signed observation policy. The effective continuation is crosswind-polar in all 16 fits, yet the training-dependent inner radius changes in seven pairs, including 10.373 → 2.590 km in the two remote tests. We cannot assign the differences individually to minimum readings, interval records, alternate observation laws or physical processes. This experiment makes no estimate of a change in fallout volume. A separate [observation-law experiment](../../../benchmarks/wrapped_angular/partial_exposure.py) addresses interpretations of the reported minima.

## Evidence and verification

[helens_refit.py](helens_refit.py) checks the legacy and revised source tables, their row identities, exact archived splits and expected eligible record counts. It computes only the [legacy fits](helens-fixed/legacy/). The [revised fits](helens-fixed/revised/) come from the matching point arm of [partial_trial.py](../../../benchmarks/wrapped_angular/partial_trial.py). Both use the accelerated wrapped-covariance engine at `5570b366`, the paired trial files at `726d1d30`, the same point law, integration power 12 for the observation corrections, and the same seeds. There are no all-station fits or field integrations here. All `*.json.gz` envelopes store the signed experiment identity, training and target row IDs, raw predictions on the log scale, numerical details and internal SHA-256. The envelope hashes in the [receipt](helens-fixed/receipt.json) are over decompressed bytes. The CSV outputs use 12 significant digits.

[helens_control.py](helens_control.py) recomputes the checks from the fit details. The worst screening mass retained is 0.9999900001, maximum expectation-propagation residual 2.686 × 10⁻⁶, lowest relative effective sample size greater than 0.999999999, and largest scramble range of the log evidence corrections 4.035 × 10⁻⁸ or less. The raw diagnostics in [numerics.csv](helens-fixed/numerics.csv) include both training sets and continuation summaries. Each pair's `event_log_score` uses the reporting bounds for a test minimum or interval. The `cdf` is evaluated at the stored log value. Compare those values only in the context of the observation type. The four `archived_*_difference` columns are accelerated revised minus published revised. For this replication check only, the historical point law also scores minima as points. Across all targets the largest absolute differences are below 8 × 10⁻¹² for both log medians, 6 × 10⁻¹⁵ for the CDF and 3 × 10⁻¹⁴ for the published-policy log score. The controlled contrasts greatly exceed those numerical differences.

For an offline check of the retained predictions, hashes, training sets and mean errors, run `python -m pytest -q tests/test_idw_control.py` from the repository root. To verify the exact experiment identities and recalculate all summaries without fitting, use a checkout containing the two source commits and the 206-site release. The command uses the repository environment and isolates the historical imports in a temporary directory.

```sh
set -eu
repo="$PWD"
python="$repo/.venv/bin/python"
d="$repo/comparisons/wrapped-angular-covariance/idw-control"
tmpdir=$(mktemp -d)
pinned="$tmpdir/pinned"
mkdir -p "$pinned"
git archive 5570b366 src | tar -xf - -C "$pinned"
git archive 726d1d30 benchmarks/wrapped_angular/partial_trial.py benchmarks/wrapped_angular/partial_exposure.py | tar -xf - -C "$pinned"
export PYTHONPATH="$pinned"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$python" "$d/helens_control.py" --verify
```

To refit both arms from those pinned sources, continue in the same shell. The supplied new output directories keep the release intact. The code resumes verified intermediate files. `--verify` requires identical uncompressed bytes and can expose small differences across platforms. Inspect such differences before drawing a scientific conclusion. For a later checkout with a superseding release, pass `--archive PATH` pointing at the original revised 206-site report, partitions and held-out files to both Helens scripts. The two fitting tables must also match the recorded hashes.

```sh
"$python" "$d/helens_refit.py" --output "$tmpdir/legacy"
(
  cd "$pinned"
  "$python" -m benchmarks.wrapped_angular.partial_trial \
    --stage holdouts --case mount-st-helens-1980 --law point \
    --inputs "$repo/data/inputs" --output "$tmpdir/revised"
)
"$python" "$d/helens_control.py" --verify --legacy "$tmpdir/legacy" \
  --revised "$tmpdir/revised/mount-st-helens-1980/p12/point"
```
