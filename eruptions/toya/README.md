# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Single) · **34.94 km³** · 123 sections, including 114 complete logs and 9 lower bounds. The segmented exponential beyond 2 cm contributes 22.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 61 / 61 | 1.226 | 1.128 |
| Spatial blocks · minimum | 9 / 9 | 0.139 | 0.136 |
| Spatial blocks · range | 43 / 43 | 0.173 | 0.173 |
| Spatial blocks · upper | 10 / 10 | 0.099 | 0.104 |
| Outer quarter · measured | 16 / 16 | 0.412 | 0.413 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 11 / 11 | 0.297 | 0.297 |
| Outer quarter · upper | 2 / 2 | 0.524 | 0.543 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Survey) · Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 124 observations · **37.26 km³ of bulk fallout** includes 25.31 km³ inside the 2.38 cm isopach and 11.95 km³ (32.1%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 33.94 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 37.26 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/toya-nopporo-reported.csv) · [Fitting CSV](../../data/inputs/toya-nopporo-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya) · [Field provenance](../../data/audits/toya/nopporo-provenance.json) · [Field audit and sensitivity](../../data/audits/toya/nopporo.md)

[Phase observations](../../data/inputs/toya-phases.csv) · [124 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 114 complete, 10 partial

The 4 cm contour encloses 120 of 124 sites. The southern lobe follows the northern Honshu stations. At the three Sapporo wells the map predicts 15.6–16.0 cm, exceeding the 10 cm at HU but below both gross ash ceilings. Offshore flanks remain sparsely constrained.

![Tōya caldera-forming eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 120 of 124 accepted records. The largest gap between station bearings spans 45.9° clockwise from 98.3°. It accounts for **5.28 km³ (14.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 20.9 cm at the vent. The nearest accepted site is 9.31 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 62 | 1.394 | 96.6% | 8 | 0.408 | 1.313 |
| Quadrants | 62 | 1.527 | 96.7% | 8 | 0.511 | 0.968 |
| Outer distance band | 16 | 0.877 | 100.0% | 1 | 0.045 | 0.430 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 50.17 | 33.9 | 322.3 | 31.2 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 23.9 and 263 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 60 | 45 | 3 | 6 | 6 |

The 62 GSJ ash localities are reconciled with original sections and core logs. The field guide adds a 5 cm bed. Three additional boreholes contribute 1.5 cm at GH99-1246, about 1 cm at BT1, and a conditional ≤65 cm at NGA-1. At C9001C the 6.5 cm continuous bed replaces the 12 cm compiled value. Dispersed ash, trace occurrences and mixed proximal deposits have separate field decisions. [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/toya-field-review-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/toya-field-review-fitting.csv) · [Field audit](../../data/audits/toya/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/README.md) | **41.1** | 27.5–63 | 22.4–121 | 1.318 | 94.1% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 42 of 45 fall inside their 95% predictive intervals. The 3 reported minima have a geographic one-sided negative log score of 0.422 on average. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Tōya caldera-forming eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/deposit.png)

The 2 cm outer contour encloses 59 of 60 sites (98.3%). The 16 cm innermost contour encloses the vent and 23 sites in one footprint. The southern sector contains 31 of the 60 sites. The oceanic arms and the near-source field between scattered exposures extrapolate beyond the measured sections. The source is the midpoint of the mapped caldera rim’s bounding box. The full-deposit view contains all 60 sites. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/toya/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The 8 and 16 cm arcs clip the frame, with the eastern 1 cm Tomakomai bed and two nearby 30 cm sections all inside 16 cm. The clipped 2–8 cm arcs surround a closed 16 cm loop, but the western Matsumae Plateau core records 1–2 cm where the map gives nearly 7 cm. Southern sections support the 2–16 cm elongation, yet both 8–10 cm Onikobe beds fall beyond 4 cm and eastern Hiroo’s 30 cm falls outside 8 cm. Compare separate coastal and marine checks at Tomakomai and Matsumae and test the southern edge against the Onikobe pair.

### Direction and field support

The largest gap between station bearings spans 46.0° clockwise from 98.2°. It accounts for **7.03 km³ (17.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 522 km | 172.5° | 0/42 | 0/3 | 3 | 0 |
| 4 | 409 km | 174.0° | 2/41 | 0/2 | 1 | 1 |
| 8 | 304 km | 175.5° | 8/37 | 0/2 | 2 | 1 |
| 16 | 196 km | 177.0° | 5/22 | — | 4 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Tōya caldera-forming eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 41.1 |
| Multi-segment exponential | 36.6 |
| Power law | 392 |
| Weibull | 33.6 |

The principal survey-majority screen retains 10 contour ranks. The power law assigns 368 km³ beyond the outer fitted rank. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/toya/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

GSJ’s independently drawn isopachs give 67–85 km³ of bulk Tōya ash, equivalent in that study to 27–34 km³ dense rock. Its larger total for the caldera-forming eruption also includes the ignimbrite. [GSJ explanatory booklet](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

## Sensitivity to field decisions

The GSJ ceiling of 10 cm at Takushin conflicts with the 100 cm printed in the original field table. Omitting it gives 43.1 km³. Substituting 100 cm gives 51.9 km³. Omitting the three dispersed-ash ceilings gives 46.9 km³. These differences are material alongside the conditional uncertainty for the selected observations. [All sensitivity refits](../../data/audits/toya/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/toya/localities.csv)

Before admission, the regional field at Tomakomai BT1 had a median of 32.6 cm. Including the roughly 1 cm bed brings the fitted median to 21.8 cm. Karumai and Ninomiya still each record 30 cm within 13 km. At Naganuma the fitted 21.2 cm satisfies the conditional 65 cm ceiling. The offshore GH99-1246 assignment remains provisional. [Core evidence, predictive intervals and local refits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/core-reinspection/README.md) · [Preceding 57-site map](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c/eruptions/toya)
