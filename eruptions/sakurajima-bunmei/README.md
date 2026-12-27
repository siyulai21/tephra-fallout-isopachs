# Sakurajima Bunmei eruption

**Eruption age** 1471–1476 CE · **Mapped fallout** P3 fallout at 119 sites including four excavations in Sōo. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 119 observations · **0.6851 km³ of bulk fallout** includes 0.5081 km³ inside the 3.36 cm isopach and 0.177 km³ (25.8%) in the segmented exponential tail. The extended-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.6621 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.6851 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-bunmei-kagoshima-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-bunmei-kagoshima-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei) · [Field provenance](../../data/audits/Sakurajima-historical/kagoshima-provenance.json) · [Field audit and sensitivity](../../data/audits/Sakurajima-historical/bunmei/kagoshima.md)

[Phase observations](../../data/inputs/sakurajima-bunmei-phases.csv) · [120 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 116 complete, 4 partial

The 4 cm outline contains 113 of 119 sites and projects well beyond the eastern excavations. The field gives 15.2 cm within the 10–20 cm Karimata range, 15.8 cm below the 20–30 cm Sekiyama-nishi range and 10.1 cm against 5 cm at Yanagisako. Local preservation varies. **Limited contour support (extended-perimeter).**

![Sakurajima Bunmei eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 113 of 119 accepted records. The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0432 km³ (6.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 770 cm at the vent. The nearest accepted site is 2.41 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 106 | 1.724 | 88.1% | 3 | 1.187 | 1.280 |
| Quadrants | 106 | 2.048 | 88.5% | 3 | 0.620 | 1.636 |
| Outer distance band | 25 | 1.202 | 100.0% | 0 | — | 0.611 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.507 | 0.6655 | 3.059 | 0.746 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.653 and 4.53 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The P3 pumice-fall sections extend northeast onto Kyushu. The incomplete 250 cm section enters at its reported minimum. Northern proximal deposits locally include density-current interbeds. A northern Kagoshima Bay core records 8 cm of fallout.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 113 | 104 | 1 | 3 | 5 |

[Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Sakurajima_Bunmei.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Sakurajima_Bunmei_fit.csv) · [Audit provenance](../../data/audits/Sakurajima-historical/bunmei/provenance.json) · [Field audit](../../data/audits/Sakurajima-historical/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/README.md) | **0.596** | 0.371–1.06 | 0.432–10.7 | 1.481 | 90.8% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Sakurajima Bunmei eruption. Solid median isopachs for 1471–1476 CE at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/deposit.png)

The 4 cm outer isopach encloses 108 of 113 modeled records. The 128 cm innermost level encloses the vent and 15 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The 128 cm loop follows thick northern beds but misses two 310 cm readings, while 8–64 cm arcs cross the poorly sampled southern flank. The 4–16 cm arcs exit east, but the 32 cm loop reaches the 8 cm Kg1 bay core while missing nearby 40–60 cm mainland beds. The 4–128 cm loops stretch east-northeast, yet the 32 cm line excludes 19 of 43 measurements at or above that level, all 16–27 km east. Compare the eastern mainland cluster with Kg1 and check northern sections for density-current interbeds before interpreting the inner loops.

### Direction and field support

The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0724 km³ (12.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 58.4 km | 73.5° | 1/101 | 0/1 | 1 | 0 |
| 8 | 41.3 km | 72.0° | 9/91 | 0/1 | 8 | 0 |
| 16 | 27.5 km | 72.0° | 10/68 | 0/1 | 8 | 0 |
| 32 | 16.9 km | 67.5° | 19/43 | 0/1 | 6 | 3 |
| 64 | 9.43 km | 61.5° | 2/22 | 0/1 | 4 | 0 |
| 128 | 5.34 km | 51.0° | 5/17 | 0/1 | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.596 |
| Multi-segment exponential | 0.379 |
| Power law | 9.4 |
| Weibull | 0.8 |

The three continuations use 15 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 9.15 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima Bunmei eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 128 cm contour rounds both flanks of the source and the regional contours elongate east-northeast. The posterior, whole-Earth integration, volume draws and geographic folds pass their recorded numerical checks. [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/report.json) · [Field study, Table 3](https://doi.org/10.3389/feart.2022.988373)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-bunmei/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-bunmei)
