# Calbuco 2015 eruption

**Eruption age** 22–23 April 2015 · **Mapped fallout** April fallout · 273 sites including three Andean lake records. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2016.02.027)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/Single) · **0.3243 km³** · 273 sections, including 264 complete logs and 9 lower bounds. The segmented exponential beyond 0.0625 cm contributes 18.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

The outer contour encloses 169 of 273 sections.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 201 / 201 | 0.667 | 0.715 |
| Spatial blocks · minimum | 9 / 9 | 0.684 | 0.684 |
| Spatial blocks · range | 54 / 54 | 0.502 | 0.529 |
| Spatial blocks · upper | 9 / 9 | 0.740 | 0.711 |
| Outer quarter · measured | 38 / 38 | 0.901 | 1.044 |
| Outer quarter · minimum | 2 / 2 | 0.761 | 0.761 |
| Outer quarter · range | 24 / 24 | 0.477 | 0.483 |
| Outer quarter · upper | 5 / 5 | 0.209 | 0.209 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.

### Joint SPS by phase

The joint fit uses bed constraints as well as section totals and bounds. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the join |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/Joint) | 0.2711 | 26.0% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/Subtotal) | 0.05115 | 34.3% |
| [A](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/A) | 0.0143 | 30.0% |
| [C](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/C) | 0.02013 | 35.6% |
| [D](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/D) | 0.01672 | 36.5% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/Unassigned) | 0.2199 | 24.1% |

All 264 complete sections constrained unassigned fallout. 247 supplied positive differences for the initial shape. The fit adjusted the initial footprint. EN02 measures A through D together. DF05 separates B and C, though B timing remains disputed. DF09-1 may include D. The new lakes constrain only the combined field. At two sites the measured bed includes Villarrica ash and gives a conditional ceiling.

The joint section fit adjusted reach and amounts. Select section totals on a phase map to see each contribution.

The soft volume range is 0.1622–0.6487 km³, based on the whole-section single field (0.3243 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 201 / 201 | 0.661 | 0.715 |
| Outer quarter | 38 / 38 | 0.991 | 1.044 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015/Survey) · April fallout · 273 sites including three Andean lake records

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 273 observations · **0.3098 km³ of bulk fallout** includes 0.2495 km³ inside the 0.0625 cm isopach and 0.06026 km³ (19.5%) in the segmented exponential tail. The quarter-perimeter screen retains 39 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3054 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3098 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/calbuco-2015-huechulafquen-reported.csv) · [Fitting CSV](../../data/inputs/calbuco-2015-huechulafquen-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015) · [Field provenance](../../data/audits/calbuco-2015/huechulafquen-provenance.json) · [Field audit and sensitivity](../../data/audits/calbuco-2015/HUECHULAFQUEN.md)

[Phase observations](../../data/inputs/calbuco-2015-phases.csv) · [273 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 264 complete, 9 partial

The northeast 0.5 cm outline encloses only 170 of 273 sites. At the new lake sites the median reaches 0.23 cm at Huechulafquen against 0.3 cm and 0.18 cm at Huaca Mamuil against a conditional 0.1 cm ceiling. Two beds also contain Villarrica ash. The thin margins and one radial holdout fold limit confidence. **Sparse training data required radial predictions in 1 held-out fold. The 0.5 cm line encloses only 170/273 records.**

![Calbuco 2015 eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 170 of 273 accepted records. The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0146 km³ (4.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 84.6 cm at the vent. The nearest accepted site is 4.26 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 202 | 1.415 | 93.1% | 8 | 1.916 | 0.732 |
| Quadrants | 202 | 1.651 | 94.9% | 8 | 2.034 | 1.167 |
| Outer distance band | 38 | 1.373 | 100.0% | 2 | 2.273 | 0.792 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.6309 | 0.3152 | 0.8791 | 0.8791 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.358 and 1.59 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 205 | 137 | 7 | 7 | 54 |

The [335 source records](../../data/audits/calbuco-2015/primary/localities.csv) cover field surveys, urban reports, lakes and the volcanic flanks. The vent lies at 72.618° W, 41.330° S. Accepted sites reach from 6.13 to 509.10 km geodesically. All lie within about 121° of bearing. A southwestern occurrence lacks a reliable depth. **A 239° gap leaves the crosswind extent poorly constrained.**

The two field feeds reverse the order of the endpoint columns. Both endpoints of each range enter the likelihood. A separate printed station table swaps latitude and longitude headings. After reconciliation, 22 of its 24 rows repeat stations in the later archive. We keep the 0.2 cm entry at lowercase c1 separately from the 18 cm at uppercase C1. Nine nominal 0.01 cm readings in the Reckziegel series remain trace candidates. In the Van Eaton survey, Cz.19 and Cz.n.a.1 are each **less than 0.01 cm**.

**Revised 18 December 2026.** [Table S3](https://doi.org/10.1002/2016GL068076) restores ten limits. Two of them, Cz.18 and CAL002, enter the survey in place of CAL020 and CAL087, described as non-primary. Three ambiguous signed ranges contribute only provisional minima. CAL006 supplies a provisional upper limit for preserved cover below 1 mm. The CAL093 field note gives 11–12 mm, ten times the depth implied by S3. We use the field note provisionally. [Source decisions and rival readings](../../data/audits/calbuco-2015/primary/README.md) · [BGS accession 114389](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md). Contains data supplied by UKRI.

[Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/calbuco-2015-primary-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/calbuco-2015-primary-fitting.csv) · [Field audit](../../data/audits/calbuco-2015/primary/README.md) · [Sources](../../data/sources/calbuco-2015/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015) · [Earlier edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/eruptions/calbuco-2015)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Measured geographic score ↓ | [Mean 95% coverage across blocks (measured beds)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/README.md) | **0.568** | 0.356–0.991 | 0.357–3.49 | 1.425 | 98.0% |

Pointwise quantile maps and whole-deposit draws give different summaries. About **56.9%** of the median-map volume lies outside the site hull, including **40.4%** beyond the farthest fitted radius. The [spatial calculation](../../comparisons/survey-extent.md) uses equal-area radii. The model draws condition on the chosen continuation and source decisions.

**The revised map integrates to 4.1% less bulk fallout.** About half the decrease comes from beyond the farthest station. Excluding the two non-primary deposits had little effect. Changing the CAL006 limit back to its old range raises the estimate by 2.7%. Treating seven tentative dustings as upper limits lowers it by 3.0%. The upper endpoint of the conditional interval is sensitive to simulation. [Sixteen source comparisons](../../data/audits/calbuco-2015/primary/README.md#what-mattered-most) · [Simulation precision](../../data/audits/calbuco-2015/primary/precision.csv)

Geographic forecasts cover 135 of 137 measurements at 95%. The table gives the four blocks equal weight. Among 136 unchanged measurements, coverage rose from 133 to 134. Five earlier misses ceased to count as measurements after their source signs were restored. The seven minima enter the fit at their lower bounds. Their separate geographic exceedance loss is 2.147 nats. At Cz.9 the forecast assigns just 1.6% probability to a depth above 3 cm. The packet's combined score of 1.773 includes all fitted events.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median Calbuco thickness at three scales, with the main lobe running northeast](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/deposit.png)

The 1 cm plotting floor encloses just **63 of 205** accepted observations. The 64 cm innermost contour encloses the vent and two sites in one footprint. The map integrates thinner fallout over Earth. See the [observation overview](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8f0c97e134a3935d5bf023a91ef84248ce45144f/eruptions/calbuco-2015/observations/overview.png) for the more distant Argentine transects. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/calbuco-2015/primary/coverage.csv)

**Geological review. Use this feature with caution.** The cropped 1–4 cm arcs and closed 8–32 cm loops trend northeast, but the unlabeled 64 cm loop contains only 55 and 58 cm readings. Northeastern transects constrain the 4–64 cm loops, while the clipped 1–2 cm arcs lack southwestern stations. The 1–64 cm loops close northeast before an off-map cluster where nearby surveys record 2 cm and 0.4–0.5 cm. Compare the two surveys near Cz.14 and Cz.15 before extending the northeastern 1 cm line.

### Direction and field support

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0279 km³ (4.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.9 km | 43.5° | 11/66 | 4/4 | 3 | 9 |
| 2 | 51.5 km | 43.5° | 6/57 | 1/1 | 1 | 6 |
| 4 | 35.6 km | 43.5° | 3/46 | — | 0 | 0 |
| 8 | 25 km | 43.5° | 4/33 | — | 1 | 1 |
| 16 | 17.5 km | 43.5° | 4/18 | — | 0 | 1 |
| 32 | 12 km | 43.5° | 0/3 | — | 0 | 0 |
| 64 | 7.55 km | 43.5° | — | — | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Calbuco](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.568 |
| Multi-segment exponential | 0.441 |
| Power law | 1.81 |
| Weibull, scale unidentified | 1.81 |

The survey-majority screen retains 33 ranks. The shared mapped core contributes 0.318 km³. **The Weibull fit reaches its power-law limit.** Both tails diverge on an infinite plane. The finite Earth cutoff gives the same result twice, so their agreement supplies no independent check. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

## What happens without the main lobe?

The northeast quadrant contains 133 measurements, 54 ranges and all 14 limits. Holding it out and applying the buffer leaves three points for training, V-627 at 1 cm, R-C6 at 0.20 cm and V-Chile_n.a.9 at 0.08 cm. All 133 median bed forecasts fall below the observed depths, 129 by more than a factor of two. Fifty-four readings exceed the upper end of the nominal 95% intervals. The other two occupied quadrants test just two measurements apiece. Across the three quadrants together the intervals cover 83 of 137 measurements.

Mean absolute log error in the large fold is **5.07** for the wrapped bed and **1.87** for geometric inverse-distance weighting. Each smaller quadrant favours the wrapped field. The equal-fold comparison and performance at a typical measured location therefore give different rankings. This tests prediction when the main plume is entirely missing from training. It cannot identify the true thickness to the southwest.

[Training and test rows](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/partitions.json) · [Fold comparisons](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/additional/calbuco-2015-337d8d3a0568/fold-scores.csv) · [Control method](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/README.md) · [Search and remaining gaps](../../data/audits/calbuco-2015/SEARCH_AND_GAPS.md)
