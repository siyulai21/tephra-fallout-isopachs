# Sparse field surveys and validation support

## Prespecified geometry checks

The first check uses the fitting tables for [June](june/provenance.json), [August](august/provenance.json) and [September](september/provenance.json). All three triggered a failure of the existing nested eligibility test before any Crater Peak fit. This document specifies an exploratory design after discovering that failure and before comparing any forecasts or changing a release. The [production rules](../../../src/empirical_isopach/core/validation.py), partitions and observation likelihood remain unchanged.

The [wrapped report](../../../src/empirical_isopach/models/wrapped_angular/report.py) fits on outer training sets and predicts their held-out events. Its buffer choice also enforces training counts in hypothetical three-way inner splits. The report uses no inner-fold tuning. A failure of this guard indicates insufficient support under the validation convention. It says nothing by itself about posterior existence, numerical integration or the truth of a deposit map.

Use three steps to distinguish a failure of the guard from inadequate support in the actual training complements.

1. Reproduce the four outer recursive geographic partitions and the three hypothetical inner partitions for each outer training set. Try the median nearest-distinct-site distance and fractions 1, 1/2, 1/4 and 0 of it. Record the exact observations, distinct locations and centered geometric rank for **every** training set. Report those quantities again for measured points excluding lower minima, for two-sided information including finite intervals, and for all positions. Use coordinates and event types only. A finite interval provides two endpoints with less information than a measured point. Never substitute its midpoint.
2. Keep the current choice wherever the existing nested requirement is feasible. If every nested test fails, mark that failure. For a separate outer-only comparison, try the same four buffer fractions in order and require the existing six point observations, four distinct locations and rank two in every geographic training complement. Require six measured points excluding source minima as well. None of the three surveys has a lower minimum. Keep the locations and number of geographic folds fixed. Repeat as a diagnostic using six two-sided observations with four distinct non-collinear locations, showing the measured component separately.
3. Only if all four-block tests fail the stricter outer count, evaluate a distinct leave-one-location-out experiment. Retain each group of exactly coincident observations together. Try the same descending buffer schedule and strict eligibility. Mark unsupported if no buffer passes. This experiment estimates prediction at one missing locality, with far less support for large-area transfer. Do not pool its scores with spatial block validation or use it to revise a published skill estimate.

Report settings in this order. Preserve the original failure in all three cases. Evaluate the existing auxiliary quadrant and distal masks at each buffer. Flag empty training or test sets and training counts below the geographic convention. No new splits, rotation, merged quadrants or default zero scores can repair them. Preserve any unsupported direction. No observations of different eruptions enter the same split. The station lists contain no linked rows in the [release linkage list](../../../src/empirical_isopach/models/wrapped_angular/validation.py).

## Conditions for any later numerical experiment

Compare model predictions only on identical held-out sites with identical exclusions per design, using the unmodified field likelihood. Keep measured-bed targets, intervals and upper-limit events distinct. Report per-fold training and test membership, point absolute log errors and their signs, predictive log scores by event type and point coverage. Preserve incompatible and unstable fits. For a test of geographical support, require the corresponding prediction outside these three deposits in a separate locked development study. No rule is selected by its effect on the inferred volume or distance to published contours. A proposal for small surveys is separate from approval to change the release method.

## What the geometry permits

These are [design diagnostics](design/receipt.json) with no fitted scores. They use every candidate [mask](design/masks.csv) from the [replay script](../../../benchmarks/spurr_1992_design.py). Distances and fractions are evaluated at full precision before rounding for display. The buffers and minimum training counts are in [eligibility.csv](design/eligibility.csv). The [angular gaps](design/geometry.csv) use geodesics from the mapped vent. Buffer distances use the same projected coordinates as the validation code.

| Eruption | Empty arc | Smallest inner point count at zero buffer | First strict outer design | Buffer km | Smallest outer point count |
|---|---:|---:|---|---:|---:|
| June | 338.94° | 2 | Leave one location out | 2.758201 | 6 |
| August | 316.59° | 5 | Four geographic blocks | 3.607057 | 6 |
| September | 321.62° | 5 | Four geographic blocks | 11.817190 | 10 |

The first preflight used 11 June sites. It failed the nested test and strict four-block test, with 4.995605 km for both the two-sided block diagnostic and strict single-location test. Adding [Manley Hot Springs](REVIEW.md#june) raised the median nearest-neighbour distance from 9.991210 to 11.032803 km even though the new locality is hundreds of kilometres from the nearest other one. June stations 5 and 6 are 5.511840 km apart in validation coordinates. At a half buffer of 5.516401 km they exclude each other when holding out just one. The quarter-buffer test loses no neighbours. The original 11 rows and their SHA-256 are recoverable from [without-manley](june/sensitivity.csv). This evidential addition preceded any comparison of predictions.

A four-block test in June cannot leave six measured points in every complement. Seven points split over four blocks must put at least two in some block. At half the median spacing, the measured training counts are 5, 4, 5 and 7. Their respective two-sided counts including intervals are 7, 7, 7 and 9. The measured positions in every block complement have rank two and cover at least four distinct sites. No point is lost to buffering at this setting. The most remote test holds two snow ceilings and one community interval. No measured-bed error or point coverage can be calculated there.

## Proposal for separate small-survey comparisons

Keep the older nested protocol whenever feasible. For a fixed model with no inner tuning, permit a separately identified **outer-only geographic test** first where all four complements pass the strict rule at one common buffer. This covers August and September. For June report the stricter single-location result separately and the prespecified two-sided four-block result as a diagnostic. For a future general two-sided protocol, consider an additional safeguard of four distinct measured sites with rank two alongside six two-sided rows in every training complement. That extra safeguard was suggested after examining the geometries. The Crater Peak surveys cannot validate it independently. Its next test should use geographically independent frozen surveys and should examine sensitivity to interval width without selecting thresholds by prediction scores.

Quadrants and the distal quarter answer different questions. Keep their labels and report the actual intersection with the geographic tests. [The overlap check](design/overlap.csv) uses the four-block buffer for each event, including the separate June diagnostic. It compares training, excluded and held-out memberships. It was added after inspecting membership, before using any model scores.

- The June and August distal tests exactly reuse geographic fold 3. In September, seven of the eight distal sites occur in geographic fold 3. The union contains nine. These tests cannot be counted as independent replications.
- For June, the two occupied quadrants would train on three and four measured points. For August both would train on five. None passes the six-measured convention at these buffers. For September all observations lie in one quadrant. Its training complement is empty, and the other three quadrants lack tests. Record these limitations explicitly.
- Single-location validation can quantify missing-site interpolation or extrapolation on the observed track. Four geographic blocks additionally test transfer across missing swaths of that track. Neither establishes the shape or absence of a deposit across an empty angular sector. A good along-track forecast alone cannot support the total integrated volume.

Return to [the field audit](README.md).

## Independent support checks for the proposed fallback

These checks were specified after seeing the geometry, before computing their results or examining Crater Peak forecasts. They do not select a validation rule or modify an observation likelihood. Use the [signed inputs](design/receipt.json) and independently reconstruct the four recursive geographic blocks, the angular quadrants, the distal quarter, buffer candidates and training complements. Compare memberships at all four fractions with the existing frozen masks. Check distinct locations explicitly. No two accepted rows in the same eruption are linked or colocated.

Test the following candidate only where the historical nested rule fails. Prefer six measured rows with four distinct measured positions and measured rank two. If every such fourfold buffer fails, require at least four measured rows at four distinct positions with rank two and at least six two-sided rows. Here “two-sided” means a measured value or two finite, unequal positive interval endpoints. It excludes upper limits and reported minima. Check all auxiliary folds at the same geographic buffer, recording failures individually. Report the stricter alternative of six measured rows for every auxiliary fit as well.

Challenge the four-plus-six candidate in three ways on the fixed training sets.

1. Count at most one two-sided datum per distinct locality. No repeated or copied evidence should establish eligibility. Separately count all intervals, those narrower than or equal to a factor of 1.5, 2 and 3, and the largest ratio in each complement. These ratios are illustrative stress points. A published geological range can have uncertain support even when its numerical width is small.
2. Repeat the counts excluding the two June community accounts, separately and together. This tests whether the support criterion depends on eyewitness input. It does not remove any observations from an actual model fit.
3. To show why width matters in a probability calculation, use the scalar Gaussian log-thickness likelihood for an interval at its log centre. Write the log width as `w`, a hypothetical conditional residual scale as `s` and `h = w / (2s)`. Dividing the negative second derivative of the log interval probability by that of a point gives `2 h φ(h) / (2 Φ(h) − 1)`, where φ and Φ are the standard normal density and distribution. It approaches one for narrow intervals and zero for wide ones. Tabulate this ratio over hypothetical log scales 0.10, 0.25, 0.50 and 1.00. Use no fitted residuals, and do not sum the ratios into an effective sample size. Curvature changes away from the centre. The multivariate field and shared measurement errors invalidate an independent-row interpretation.

Keep the stricter measured-only single-location experiment for June. Re-evaluate its minimum support with just the two named June reports excluded from the counts. The objective is to reveal sensitivity of eligibility, including where a proposed test is unsupported.

## Results of the support checks

[Independent code](../../../benchmarks/spurr_1992_support.py) reads only the signed CSVs plus the earlier mask record and receipt for comparison. It separately projects the positions, bisects twice by longest axis, obtains quadrants by sign, sorts radial distances and applies nearest-site buffers. All 156 outer, auxiliary and single-location masks agree, including empty and unsupported splits. The three case sizes divide evenly into quarters, all radii are distinct, and each episode has distinct accepted coordinates. Different conditions elsewhere need explicit grouping, a tie rule and checks for linked publications of one occurrence.

[Support counts](design/support.csv) show how many folds pass the measured rule or the four-plus-six candidate. `measured_spread` requires four distinct non-collinear measured sites. `strict` requires six measured sites as well. `mixed` requires at least six two-sided readings in total and `mixed_le_1p5` counts only intervals with upper/lower ratio at most 1.5 toward the six. Empty folds always fail. `counting` names the omission in the counts alone.

| Design and buffer | Measured only | Four plus six | Four plus six, ratio ≤ 1.5 |
|---|---:|---:|---:|
| June geographic, 5.516401 km | 1 of 4 | 4 of 4 | 4 of 4 |
| June quadrant, same buffer | 0 of 4 | 1 of 4 | 0 of 4 |
| June single locations, 2.758201 km | 12 of 12 | 12 of 12 | 12 of 12 |
| August geographic, 3.607057 km | 4 of 4 | 4 of 4 | 4 of 4 |
| August quadrant, same buffer | 0 of 4 | 2 of 4 | 1 of 4 |
| September geographic, 11.817190 km | 4 of 4 | 4 of 4 | 4 of 4 |
| September quadrant, same buffer | 0 of 4 | 0 of 4 | 0 of 4 |

The proposed June block test relies on counting Finger Lake as a measured point. Dropping it from the counts leaves only three measured positions for fold 1, and only six of twelve single-location complements retain six measured points. Removing just Manley from the counts leaves all four geographic folds eligible. Removing both reports leaves two. June quadrant 3, the only eligible direction, depends on counting both named reports. In August, only quadrant 0 survives the factor-of-1.5 stress. The other quadrant's training intervals are A2, A13 and A23. Their upper/lower ratios are 2, 4 and 2. A narrower two-sided requirement affects the interpretation of optional directional results here more than the four-block design.

[The interval calculation](design/widths.csv) illustrates the limits of counting endpoints. At a hypothetical log scale of 0.25, the centred scalar curvature ratio is 0.976 for June station 3, 0.799 for station 8 and 0.507 at Manley. A13's 2–8 mm envelope has a ratio of just 0.048 at this scale, but 0.507 at a scale of 0.50. A single count threshold cannot measure information content across these records. Retain the published ranges in full and report where the validation test needs their support. Requiring direct measurements only remains the stricter comparator.
