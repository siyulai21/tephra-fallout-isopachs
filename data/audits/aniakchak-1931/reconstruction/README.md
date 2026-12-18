# Aniakchak T1 reconstruction

**Decision on 18 December 2026 UTC.** Publish the [opening fall at Main Crater](../../../../eruptions/aniakchak-1931-t1/README.md) provisionally. The reconstruction adds Alaska to the atlas. It supports a thick northern lobe conditional on the mapped ash correlations. Its central footprint conflicts with field observations and its distant extent depends heavily on a few thin beds. Defer a [whole-eruption estimate](../T2.md) until the later airborne deposits can be separated from other material. No new likelihood, site or preferred vent was selected from these comparisons.

[Field readings and sample crosswalk](READINGS.md) · [Signed protocol](../PROTOCOL.md) · [Incomplete-section test](DISTANCE.md) · [Study inputs](../plan.csv) · [Conditional volume draws](../../../../eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/earth-integrals.json)

## How much of the estimate depends on extrapolation?

![Removing all six incomplete sections nearly doubles the integral. In the largest model draws almost all the volume lies beyond 30 km.](distance.png)

**A. Removing incomplete sections.** The six sites are split by the radius of the farthest complete bed (11.05 km). The inner group is 46, 47 and 62. The outer group is 52, 53 and 66. The two-by-two comparison was [fixed after the main effect was known](DISTANCE.md), before fitting the two intermediate cases. It tests influence within the released fitting policy. In all four fits the bands stay fixed to the original survey.

| Omission | Inside 11.05 km | 11.05–15.53 km | Beyond 15.53 km | Bulk km³ |
|---|---:|---:|---:|---:|
| None | 0.02281 | 0.00560 | 0.01758 | 0.04600 |
| Inner only | 0.02877 | 0.00883 | 0.03097 | 0.06857 |
| Outer only | 0.02240 | 0.00608 | 0.01952 | 0.04799 |
| All six | 0.02952 | 0.01190 | 0.04801 | 0.08943 |

Removing the inner group first adds 0.02257 km³ and removing it last adds 0.04143 km³. For the outer group the changes are 0.00199 and 0.02086. Averaging the two orders assigns **73.7% of the increase to the inner group**. The 0.01887 km³ interaction makes either order alone misleading. Meanwhile **70.1% of the extra volume lies beyond the farthest original site**. Both majorities hold at both [quadrature resolutions](bands.csv). The largest relative change in a band is below 0.0003%. The results mix distance, depth, direction, preservation and position quality. They cannot establish which group is less reliable or that the larger estimate is more accurate.

**B. Where the largest volumes come from.** In a separate retrospective check, recomputing each of the 32,768 [coherent draws](../../../../benchmarks/aniakchak_1931_draws.py) in five annuli recovers its original volume to relative tolerance 10⁻⁹. Pool the two populations. Select draws by total volume in the middle decile (45th to 55th percentile) or at and above the 97.5th percentile. Compare each draw's *fraction* beyond the three radii. The [quantiles of those fractions](draws.csv) describe each selected group.

Among the 820 largest draws, 820 place most of the volume beyond 30 km, and 470 beyond 300 km. The middle decile counts are 230 and zero out of 3,276. The very high volumes come from assumed persistence of thin fallout over great areas. No survey observation reaches 16 km. Even the [mapped median](../../../../comparisons/survey-extent.csv) puts 38.2% of its volume beyond the farthest station and 56.6% outside the convex hull. These last two regions overlap.

The conditional median volume is 0.06598 km³. Integrating the pointwise median gives 0.04601 km³. The conditional 95% endpoints are 0.02548 and 1.884 km³. The upper endpoint was 2.077 with 4,096 draws per population. At 16,384 it differs by 13.9% between populations relative to the pooled endpoint, close to the 15% tolerance. Retain the conditional interval with a warning about simulation precision and unverified distal behavior. Neither this calculation nor the pointwise quartile maps account for all field interpretations.

## Which predictions fail?

All four geographic, four quadrant and one distal partition passed the numerical checks. The [nine masks](../validation-masks.csv) agree exactly for trained, withheld and excluded stations. Identify a row by its physical line in the input, starting at 2. The nested buffer was 0.90418 km.

| Test | Original score | Fitted point 95% | Measured beds, score and 95% | Minimum events and score | Intervals and score |
|---|---:|---:|---:|---:|---:|
| Geographic | 2.289 | 94.4% | 24 · 1.889 · 92.9% | 6 · 1.172 | 7 · 3.613 |
| Quadrant | 2.598 | 75.0% | 24 · 2.668 · 75.0% | 6 · 2.125 | 7 · 3.415 |
| Distal | 2.865 | 66.7% | 4 · 2.035 · 75.0% | 5 · 2.727 | 1 · 2.753 |

Scores are mean negative log densities for measured beds or negative log probabilities for events. Retain the original mixed score with minima fitted as points. The [separate scores](../../../../comparisons/field-validation.csv) use the exceedance probability for each minimum. Average eligible folds equally except in the last column, which pools interval reports. Across rows the geographic test covers 22 of 24 measured beds at 95%, missing 45 and AC-01. The distal test misses 51 (2.8 cm against a median prediction of 0.00167 cm).

In the [paired rows](holdouts.csv), depths refer to preserved beds. An empty upper endpoint denotes a minimum. The `lo` and `hi` columns bound the distal minus comparison absolute log error over all compatible depths. The `loss` columns give differences in the class-specific negative log scores. Positive differences penalize the distal predictions. At 52 and 53 the distal medians are 0.00000747 and 0.0000154 cm and the probabilities of reaching 1 cm are 0.00351 and 0.00320. The [field recheck](READINGS.md#rechecking-the-forecast-failures) retains both readings. The two sites change a [cross-survey conclusion](../../../../docs/methods/target-robustness.md#compare-holdouts-on-the-same-field-rows) even though their complete thicknesses remain unknown.

## Release question fixed on 18 December 2026 UTC

Can we publish a qualified reconstruction of the opening fall at Main Crater? Use the existing [field decisions](../README.md), [signed comparison](../PROTOCOL.md) and [nine partitions](../validation-masks.csv) without changing sites, vent, criteria or masks. Start from `f8a75ce66628b250f79f56bb618107c5d55526d0`. The [candidate roster](../../../../docs/research/field-candidates.json) records an earlier accelerated fit. The previous handover reports a successful packet check, but the packet and any earlier sensitivity outcomes are unavailable here. The previous field evidence, geometry, original estimates and earlier decisions are known. This is a development replication.

1. Replay the first tier with the reference backend at `e86ccf319455058f8f9499b52595e6a2e7630ddb`, the signed design with the specified engine. Check the ten runs before spending time on the second tier. Retain failures. Run the eight remaining contrasts if the first tier can be verified.
2. Run the current release independently with the accelerated backend, preserving the registered survey and the nine masks. The engine digest now covers revised coverage wording and will also cover relief for Alaska. Check that only presentation changed in the engine sources. Compare the principal quartile and median integrals with the reference. Investigate relative changes above 0.1% and any change of effective mode or numerical verdict. Repeat the same sensitivity tiers on the release backend and check the registered flags, interpreting discrepancies before use.
3. Publish the unit if the observations and reconstruction replay, documenting field conflicts and material sensitivity beside the volume. Separate field uncertainty from numerical failures. Withhold claims about unsupported regions or phases. In particular test the central disk against the evidence at the crater wall. For prediction, report the original scores and distinguish measured beds, ranges and threshold events. No test establishes the true volume or total 1931 fall.
