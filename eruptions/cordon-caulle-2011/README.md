# Cordón Caulle 2011 eruption

**Eruption age** June 2011 · **Mapped fallout** Preserved fallout · 108 sites including Brazo Rincón and Cardenal Samoré. [Dating reference](https://doi.org/10.1007/s00445-014-0898-3)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 108 observations · **2.488 km³ of bulk fallout** includes 1.089 km³ inside the 1.19 cm isopach and 1.399 km³ (56.2%) in the segmented exponential tail. The quarter-perimeter screen retains 22 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 2.365 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 2.488 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cordon-caulle-2011-samore-reported.csv) · [Fitting CSV](../../data/inputs/cordon-caulle-2011-samore-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011) · [Field provenance](../../data/audits/cordon-caulle-2011/samore-provenance.json) · [Field audit and sensitivity](../../data/audits/cordon-caulle-2011/SAMORE.md)

[Phase observations](../../data/inputs/cordon-caulle-2011-phases.csv) · [109 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 50 complete, 59 partial

The 1 cm contour encloses 103 of 108 sites. The southeast lobe extends beyond the surveyed steppe. The field gives 22.2 and 34.1 cm at the two Cardenal Samoré forest plots, compared with about 50 cm at each. More than half the volume depends on extrapolation. **More than half of the estimate depends on extrapolation.**

![Cordón Caulle 2011 eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 103 of 108 accepted records. The largest gap between station bearings spans 129.9° clockwise from 183.2°. It accounts for **0.0115 km³ (0.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 283 cm at the vent. The nearest accepted site is 3.29 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 12 | 1.468 | 95.0% | 92 | 1.025 | 0.821 |
| Quadrants | 12 | 1.971 | 81.8% | 92 | 1.404 | 1.408 |
| Outer distance band | 2 | 1.166 | 100.0% | 23 | 1.345 | 0.700 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/Joint) | 2.386 | 77.2% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/Subtotal) | 2.267 | 80.3% |
| [A](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/A) | 0.122 | 83.1% |
| [B](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/B) | 0.1669 | 75.7% |
| [C](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/C) | 0.332 | 95.8% |
| [D](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/D) | 0.3632 | 95.3% |
| [E](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/E) | 0.3314 | 96.8% |
| [F](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/F) | 0.1826 | 91.3% |
| [H](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/H) | 0.1733 | 44.2% |
| [K1](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/K1) | 0.1098 | 73.7% |
| [K2](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/K2) | 0.09183 | 33.8% |
| [K3](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/K3) | 0.1176 | 62.7% |
| [K4](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/K4) | 0.276 | 65.0% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011/Unassigned) | 0.1193 | 17.6% |

All 50 complete sections constrained unassigned fallout. 27 supplied positive differences for the initial shape. The fit adjusted the initial footprint. The two Cardenal Samoré forest floors preserve about 50 cm each without separating the pulses. Both forest retention and thin ash beyond the southeast corridor affect the remainder. The joint field has larger blocked and distal errors on measured sections than the single field.

Only one bracket constrains the extrapolation for E, C, D.

The soft volume range is 1.244–4.976 km³, based on the published single field (2.488 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 45 / 45 | 0.895 | 0.726 |
| Outer quarter | 9 / 9 | 0.833 | 0.525 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 4.617 | 2.348 | 14.55 | 14.55 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.93 and 16.7 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 76 | 75 | 1 | 0 | 0 |

The 96 surveyed sections include 75 positive whole-unit thicknesses and a 3 cm minimum from a partial section. Nineteen zeros and one blank total have no quantified local detection threshold. [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/cordon-caulle-2011-unit-i-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/cordon-caulle-2011-unit-i-fitting.csv) · [Field audit](../../data/audits/cordon-caulle-2011/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cordon-caulle-2011)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/README.md) | **0.632** | 0.391–1.17 | 0.355–4.88 | 1.672 | 84.2% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 64 of 75 fall inside their 95% predictive intervals. The 1 reported minimum has a geographic one-sided negative log score of 9.189. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cordón Caulle 2011 eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 59 of 76 sites (77.6%). The 32 cm innermost contour encloses the vent and 2 sites in the same footprint. Seventy of 76 sections lie east or southeast of the source. The 1 cm display floor leaves some sub-centimetre sites outside the outer contour. The upwind outline has little field support. The full-deposit contour view contains 74 sites. The observation atlas locates all 76. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/cordon-caulle-2011/coverage.csv)

**Geological review. Use this feature with caution.** The 1–16 cm arcs turn tightly around northwestern stations, while the southeastern 32 cm loop encloses 55 and 86 cm beds but misses a 38 cm bed. The 1–2 cm lines exit southeast, and the closed 4–32 cm loops place several 20–28 cm beds between 8 and 16 cm. The 1–32 cm plume follows southeastern stations, but the 1 cm tip lies about 33 km beyond them and the 2 cm loop misses PC-038’s 3 cm minimum. Check the 16–32 cm crossings along the southeastern transect and the unresolved zero entries near PC-GPS157.

### Direction and field support

The largest gap between station bearings spans 167.7° clockwise from 158.3°. It accounts for **0.0107 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 143 km | 124.5° | 7/62 | 0/1 | 3 | 0 |
| 2 | 88.3 km | 126.0° | 2/41 | 1/1 | 6 | 0 |
| 4 | 61 km | 127.5° | 0/34 | — | 5 | 0 |
| 8 | 43.7 km | 129.0° | 1/19 | — | 2 | 0 |
| 16 | 31.3 km | 130.5° | 9/17 | — | 0 | 0 |
| 32 | 21.6 km | 130.5° | 3/5 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cordón Caulle 2011 eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.632 |
| Multi-segment exponential | 0.29 |
| Power law | 0.711 |
| Weibull | 0.711 |

The principal survey-majority screen retains 17 contour ranks. The power law assigns 0.49 km³ beyond the outer fitted rank. Its fitted infinite-plane tail is finite. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Pistolesi et al. obtained 0.44–0.88 km³ for A–F using alternative thinning fits and reported a mean of 0.75 km³. Later eruptive units have separate volumes. [Field study](https://doi.org/10.1007/s00445-014-0898-3)

## Sensitivity to field decisions

Removing the 6 mm Ingeniero Jacobacci deposit lowers the median to 0.479 km³. Removing the 86 cm Río Gol Gol section gives 0.584 km³. Removing the two stations with negative subtotals in the original Word table gives 0.642 km³. The survey’s individual UTM zones and the 2011 vent position are essential to the map. [All sensitivity refits](../../data/audits/cordon-caulle-2011/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/cordon-caulle-2011/localities.csv)
