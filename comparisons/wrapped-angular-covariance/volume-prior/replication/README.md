# How much of Enco’s upper tail can the simulation resolve?

**An eightfold increase in draws leaves the reference case open.** With the original spatial model and an independent reference volume, the estimated probability above 100 km³ fell from 2.506% in the pilot to 2.382%. The simultaneous simulation interval spans 2.165% to 2.614%. The apparent change of side at 2.5% is inconclusive. The 100 km³ threshold diagnoses extrapolation. It is neither a geological cutoff nor an estimated maximum for this deposit.

[Design](DESIGN.md) · [Recovery](RECOVERY.md) · [All 189 intervals](intervals.csv) · [Stream results](estimates.csv) · [Warnings](sensitivity.csv) · [Log evidence](comparisons.csv) · [Earlier study and continuous bounds](../README.md)

## The centre and the tail tell different stories

![Simulation intervals for nine Enco models. Under the large independent prior the median moves right of the original result and the 97.5th percentile moves left. The original-shape reference intervals cross the two equivalent thresholds.](enco-intervals.png)

One reversal follows directly from the fixed comparisons. With the original shape, the large independent-volume prior raises the posterior median from 1.81 to 2.15 km³. Even the upper simulation limit on the former (1.85) falls short of the lower limit on the latter (2.10). Yet the original 97.5th percentile has a **lower** simulation limit near 1,695 km³, above the large prior’s **upper** limit near 1,092. By continuity, the two volume CDFs cross. For example, 2 and 1,200 km³ lie in the two gaps. These examples were chosen after the calculation. The inference uses the simultaneous limits on the registered quantiles, without testing new thresholds.

The reversal compares two different ways of defining amplitude. It coexists with [a strict ordering](../ORDER.md) **within** a family of independent priors shifted by a constant. At 100 km³ the original and large-prior probability intervals overlap. Two point estimates alone would suggest a ranking there.

### Enco results by shape and amplitude

Values in brackets give 95% simultaneous **simulation** limits for each quantity across the entire study. A dagger indicates a spread greater than 0.1 in log upper percentile across the four streams. Display values are rounded. Decisions use the stored limits.

| Shape | Amplitude law | 97.5th percentile in km³ | Probability above 100 km³ in % |
|---|---|---:|---:|
| Original | Original † | 2,687 [1,695, 4,610] | 5.78 [5.35, 6.24] |
| Original | Planar shift † | 70.2 [59.9, 83.7] | 2.03 [1.83, 2.26] |
| Original | Independent, small | 24.6 [22.6, 26.9] | 0.83 [0.75, 0.93] |
| Original | Independent, reference † | 91.3 [76.9, 109.1] | 2.38 [2.16, 2.61] |
| Original | Independent, large † | 875 [693, 1,092] | 6.12 [5.61, 6.66] |
| Tapered | Original † | 24.0 [21.7, 26.9] | 0.60 [0.47, 0.75] |
| Tapered | Independent, small | 13.6 [12.9, 14.5] | 0.17 [0.13, 0.23] |
| Tapered | Independent, reference | 21.1 [19.4, 23.2] | 0.42 [0.33, 0.52] |
| Tapered | Independent, large | 37.3 [32.7, 43.0] | 0.94 [0.74, 1.17] |

The same independent reference prior gives sharply different upper tails on the original and tapered shapes. The simultaneous limits separate at both the 97.5th percentile and 100 km³. This sensitivity to spatial assumptions remains even when total volume is drawn independently *before* observing thickness.

Across all three surveys two estimates clear 2.5% from above, 24 from below, and one remains unresolved. All 18 Pollena and Cordón Caulle I upper simulation limits on this probability are below 0.73%. The decisions match when made by comparing the 97.5th percentile with 100 km³. These are equivalent for the continuous, strictly increasing CDFs here. The two checks share data and are not independent confirmations.

## What the intervals cover

The [registered design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7f76cfb247eee375cbf6654584b1cacbaa622509/comparisons/wrapped-angular-covariance/volume-prior/replication/DESIGN.md) fixes three surveys, two spatial shapes and four fresh streams of 16,384 proposals for each pair. The same proposals serve all amplitude comparisons within each pair. There are 393,216 new draws. None of the 49,152 pilot draws enters a new estimate. The survey inputs include the original point treatment of minima. All fits here are development cases.

Each probability is a ratio of expectations. A proposal contributes a bounded weighted CDF and its normalizing mass, averaging the 24 prior components within the proposal where applicable. The two nonnegative tests in the [design](DESIGN.md#simultaneous-simulation-uncertainty) have unit expectation at a true scalar value for independent proposals. Inverting each direction at 7,560 controls the probability of any false rejection across 189 scalars by the union bound. The bound does not require independence across models, thresholds or quantiles.

The family covers the numerical posterior calculated with the **specified spatial rule** under ideal independent draws. It excludes systematic errors in quadrature, likelihood, random generator, arithmetic, priors and field data. A simulation interval for a percentile measures how precisely it was computed. The posterior interval from the 2.5th to 97.5th percentile describes dispersion under an assumed model. Neither promises geological coverage. Only strict separation supports a directional contrast with this calculation. It does not establish the ranking of continuous spatial integrals.

## Precision and counterchecks

- All 24 [stream pairs](draws/) replayed the original input hashes, proposal labels and conditional scalars. The [pilot calculation](draws/pilot_replay.csv) agreed to within 4.76 × 10⁻¹⁰. An alternative mixture calculation agreed on all 189 pooled targets to within 2.37 × 10⁻¹². These tolerances are absolute on log quantiles or linear probabilities. Very small probability discrepancies can meet them with little relative accuracy.
- The 6 × 225,792 finite-precision cumulative weights retain the [known plateaus](../REPLAY.md). Between 86,507 and 174,742 labels per proposal have no increase. Their summed proposal probability is at most 7.20 × 10⁻¹⁷ per proposal law. None was selected. Exactly one fresh draw had the extreme configuration of 192 km core, 30 km reach and eccentricity 0.98, under tapered Enco. Its reuse across four amplitude laws is a single visit.
- No paired disk check required refinement. The largest absolute change in a pooled log quantile between coarse and final rules was below 1.65 × 10⁻⁷. The largest pooled absolute control discrepancy in log evidence was 0.00186 after rounding. Pooled effective counts range from 93.4% to 99.97% of 65,536. Every stream exceeds 15,275 of 16,384 and the largest normalized pooled weight is below 0.000028.
- **Seven** of 27 upper percentiles trip the 0.1 log-spread warning, down from 25. Five are marked above. Pollena with original shape and original or large amplitude accounts for the other two. The Enco tapered control is just over the boundary at 0.1000234. All other stream flags clear. Nineteen pilot estimates fall outside the new intervals. The pilot estimates are themselves noisy and correlated. This count cannot estimate the coverage of the tests.
- Inverting the tests gave 325 bracketed endpoints with the prescribed accept and reject signs. For the other 53 endpoints the interval widens to probability zero. Thirteen pooled Earth exceedances underflow to zero in linear arithmetic while the archived log probabilities remain finite. A zero count or tiny conditional tail does not establish a physical upper bound. Prefer the [continuous inequalities](../BOUND.md) for that question.

## Decision

Keep the warnings and the released method. Do not extend or pool this fixed study to obtain a different threshold result. The sensitivity to shape and independent volume is already large relative to simulation noise. Next test recovery on independently specified fields with known integrals and blind spatial predictions, including poorly observed distal settings and genuinely large deposits. Any further sampling near 2.5% needs its own design, precision target and reason to expect a scientific decision to change.

For a quick offline check, run `python -IS benchmarks/wrapped_angular/volume_records.py`. [Recovery instructions](RECOVERY.md) distinguish the tabular checks, conditional replay, test inversion and complete spatial integrations.
