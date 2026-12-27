# Cerro Hudson eruption

**Eruption age** 8–15 August 1991 · **Mapped fallout** Both August falls · 27 minima, five ranges and 98 measured beds. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Eruptions)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 130 observations · **3.172 km³ of bulk fallout** includes 1.866 km³ inside the 2 cm isopach and 1.306 km³ (41.2%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.168 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.172 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-1991-expanded-reported.csv) · [Fitting CSV](../../data/inputs/hudson-1991-expanded-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991) · [Field provenance](../../data/audits/hudson-1991/aysen-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-1991/PHASES.md)

[Phase observations](../../data/inputs/hudson-1991-phases.csv) · [135 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 95 complete, 40 partial

The 2 cm outline encloses 123 of 130 sites along a southeast axis. The native fit places AY20 outside at 0.67 cm against 1.5–2.5 cm. In the intermediate view the thick core follows the southern flank of the main station cluster. Only 35% of the 2 cm perimeter falls within the station hull. Distal measured loss rises and quadrant coverage remains low. A one-doubling tail gives 3.17 km³. **Sparse training data required radial predictions in 1 held-out fold.**

![Cerro Hudson eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 123 of 130 accepted records. The largest gap between station bearings spans 192.7° clockwise from 169.1°. It accounts for **0.122 km³ (3.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 371 cm at the vent. The nearest accepted site is 35.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 98 | 0.572 | 96.0% | 27 | 1.409 | 0.337 |
| Quadrants | 98 | 3.180 | 63.3% | 27 | 2.176 | 3.183 |
| Outer distance band | 25 | 1.027 | 76.0% | 5 | 1.233 | 0.437 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Joint) | 8.46 | 81.7% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Subtotal) | 2.949 | 63.1% |
| [II-A+II-B+II-C+II-late](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/II-A%2BII-B%2BII-C%2BII-late) | 2.949 | 63.1% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Unassigned) | 5.511 | 91.7% |

All 95 complete sections constrained unassigned fallout. 93 supplied positive differences for the initial shape. The fit adjusted the initial footprint. The mapped package combines Phase II beds. Phase I fallout and incomplete separation of the two August falls may contribute to the difference. About 82% of the joint estimate depends on the tails. The sum exceeds twice the single-field estimate.

The soft volume range is 1.586–6.344 km³, based on the published single field (3.172 km³). It applies once to the sum.

**Extrapolation warning.** The sum is 2.67 times the reference and falls outside this range.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 90 / 90 | 0.379 | 0.312 |
| Outer quarter | 18 / 18 | 0.407 | 0.358 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 7.529 | 3.419 | 10.82 | 10.82 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3 and 29.2 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 123 | 122 | 0 | 0 | 1 |

The phase II reconstruction combines measured sections, lake cores, mapped field readings and local reports. The audit checks the older sections against later surveys and keeps the earlier 8 August pulse separate.

The [Argentine review](../../data/audits/hudson-1991/argentina/README.md) adds the 8 cm section at Los Antiguos and a lower-confidence 3–4 cm documentary range for Perito Moreno. The coordinates represent the two settlements. Three coherent beds between them share a reported 2.2–6 cm preserved range. The individual readings and original surface conditions remain unresolved. The coastal 1–2 cm report still has no station assignment.

[Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-phase-ii-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-phase-ii-fitting.csv) · [Field audit](../../data/audits/hudson-1991/README.md) · [Sources](../../data/sources/hudson-1991/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/README.md) | **4.28** | 2.04–11.2 | 2.08–253 | 0.858 | 88.6% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 108 of 122 fall inside their 95% predictive intervals. Perito Moreno contributes one interval likelihood.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cerro Hudson eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/deposit.png)

The 4 cm outer contour encloses 114 of 123 sites (92.7%). The 32 cm innermost contour encloses the vent and 6 sites in one footprint. The 123 sites span 35.8–175.3 km at bearings of 111–169°. Two small clusters contain 96 sites. Neither the ice-covered inner 35 km nor the reported secondary maximum around 500 km in Argentina has a fitted measurement. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/hudson-1991/coverage.csv)

The contour panel frames the 4 cm isopach. Four accepted observations lie outside that frame, including Perito Moreno. The [wider evidence map](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/hudson-1991/argentina/field-context.png) shows all fitted locations and the Argentine survey. [Perito Moreno atlas detail](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8f0c97e134a3935d5bf023a91ef84248ce45144f/eruptions/hudson-1991/observations/detail-05.png) · [Source figure and readings](../../data/audits/hudson-1991/argentina/readings.md)

**Geological review. Use this feature with caution.** Eight southeast sections constrain the 32 cm rim, but 4–16 cm sweep across the unsampled northwest and 4–8 cm leave the frame. The 16–32 cm loops follow the southeast transect, but 8 cm encloses the 5 cm Villa Cerro Castillo bed and 4 cm exits east. The 4–32 cm lines close southeast, but 7–8 cm beds near Los Antiguos lie outside 4 cm and four sites fall beyond the frame. Check the Chile Chico to Perito Moreno transect on a wider frame and compare these readings with the southern flank around Lake Jeinimeni.

### Direction and field support

The largest gap between station bearings spans 302.1° clockwise from 169.1°. It accounts for **2.16 km³ (50.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 123 km | 123.0° | 2/106 | — | 10 | 0 |
| 8 | 87.4 km | 124.5° | 31/53 | — | 31 | 0 |
| 16 | 63.3 km | 124.5° | 1/9 | — | 0 | 0 |
| 32 | 45.9 km | 126.0° | 1/7 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cerro Hudson eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 4.28 |
| Multi-segment exponential | 3.55 |
| Power law | 4.88 |
| Weibull | 4.88 |

The site-brackets-only screen retains 17 contour ranks. The power law assigns 1.77 km³ beyond the outer fitted rank. Its infinite-plane tail is finite. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hudson-1991/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Lake focusing, compaction, landscape redistribution and the dates of the different surveys can all affect retained thickness. The broad distal and upwind field relies heavily on extrapolation. A whole-quadrant holdout would leave the training set empty. Removing the seven mapped readings increases the estimated volume. Removing the Naranjo town reports moves it in the opposite direction. A tight group of repeated sections provides local information and little independent evidence about other sectors.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 116.7° toward Perito Moreno. The previous table used the 168.6° bearing toward H91-N02. The new omission runs use the same Perito Moreno bearing as the new principal run.

| Survey choice | Sites | Median integral (km³) | Los Antiguos median (cm) | Perito Moreno median (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|---:|
| Accepted sites | 123 | 4.285 | 3.81 | 1.89 | 240 |
| Omit both Argentine settlements | 121 | 3.678 | 2.95 | 1.13 | 180 |
| Omit Perito Moreno | 122 | 3.796 | 3.09 | 1.22 | 185 |
| Use the Perito Moreno 2 cm estimate | 123 | 3.946 | 3.38 | 1.47 | 205 |
| Use the Perito Moreno 6 cm estimate | 123 | 4.941 | 4.33 | 2.55 | 300 |
| Omit Los Antiguos | 122 | 4.220 | 3.67 | 1.82 | 235 |
| Use the 20 cm Los Antiguos estimate | 123 | 4.284 | 4.16 | 2.13 | 260 |
| Exclude lake cores | 90 | 3.446 | 4.91 | 2.03 | 255 |
| Exclude the 2020 survey | 27 | 5.377 | 3.27 | 1.59 | 210 |
| Omit the seven Banks and Iven sites | 116 | 7.102 | 3.12 | 1.90 | 240 |
| Use the alternative map registration | 123 | 4.297 | 3.81 | 1.89 | 240 |
| Omit Naranjo town reports | 114 | 2.242 | 4.52 | 1.99 | 235 |
| Omit the Kratzmann sections | 115 | 5.125 | 4.51 | 3.97 | 340 |

[All sensitivity refits](../../data/audits/hudson-1991/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/hudson-1991/localities.csv) · [Omitted site inventory](../../data/audits/hudson-1991/archive-sites.json)
