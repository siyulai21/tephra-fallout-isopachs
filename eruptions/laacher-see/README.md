# Laacher See eruption

**Eruption age** 13,006 ± 9 cal yr BP · **Mapped fallout** Lower, middle and upper Laacher See Tephra airfall. [Dating reference](https://doi.org/10.1038/s41586-021-03608-x)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 166 observations · **22.37 km³ of bulk fallout** includes 19.26 km³ inside the 0.297 cm isopach and 3.114 km³ (13.9%) in the segmented exponential tail. The extended-perimeter screen retains 41 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 21.97 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 22.37 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/laacher-see-nussbaumer-reported.csv) · [Fitting CSV](../../data/inputs/laacher-see-nussbaumer-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see) · [Field provenance](../../data/audits/Laacher-See/second-review/nussbaumer-provenance.json) · [Field audit and sensitivity](../../data/audits/Laacher-See/second-review/swiss-members.md)

[Phase observations](../../data/inputs/laacher-see-phases.csv) · [166 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 53 complete, 113 partial

The 0.5 cm line encloses 123 of 166 records. The main lobe trends northeast. Control to the northwest is sparse. The four Rösch sites lie south of the outline. The map gives about 0.46 cm across them, missing the local spread of 0.2–1 cm. Treat nearby cores as correlated. At Nickenich the fitted 357 cm falls below the 419 cm minimum. The join extrapolates far outside the sampling hull. Only ULST is independently mappable. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 123/166 records.**

![Laacher See eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 123 of 166 accepted records. The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.738 km³ (3.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 634 cm at the vent. The nearest accepted site is 2.36 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 88 | 1.574 | 91.2% | 9 | 1.345 | 0.915 |
| Quadrants | 88 | 1.675 | 93.9% | 9 | 1.633 | 1.163 |
| Outer distance band | 17 | 1.195 | 94.1% | 0 | — | 0.664 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see/Joint) | 30.55 | 15.3% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see/Subtotal) | 2.567 | 11.3% |
| [ULST](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see/ULST) | 2.567 | 11.3% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see/Unassigned) | 27.98 | 15.6% |

All 53 complete sections constrained unassigned fallout. 38 supplied positive differences for the initial shape. The proposed change did not improve the regularized joint fit. ULST is the only independently mapped phase. Whole-deposit sections constrain the joint sum and can support a separate unassigned excess where observed thickness exceeds ULST.

The soft volume range is 11.19–44.75 km³, based on the published single field (22.37 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 10 / 36 | 1.050 | 1.272 |
| Outer quarter | 4 / 4 | 0.848 | 0.477 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 36.95 | 22.22 | 37.16 | 20.48 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 18.3 and 85.6 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The eruption dispersed ash from the East Eifel. The second review reconciles LSTbase entries with primary section and core logs across central and northern Europe.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 149 | 79 | 9 | 8 | 53 |

[Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Laacher_See_second_review.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Laacher_See_second_review_fit.csv) · [Field audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d389c6acdfff0b674939f22e17a25764d9977261/data/audits/Laacher-See/second-review/README.md) · [Observation atlas and site index](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d389c6acdfff0b674939f22e17a25764d9977261/eruptions/laacher-see/observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/README.md) | **18.8** | 13.4–27.1 | 14.5–35.3 | 1.616 | 97.6% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Laacher See eruption. Solid median isopachs for 13,006 ± 9 cal yr BP at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 85 of 149 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 256 cm innermost level encloses the vent and 9 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/deposit.json)

**Geological review. Use this feature with caution.** The 8–128 cm arcs leave the frame to the north or east, and the 256 cm loop fits thick eastern beds but encloses 100 cm at Brohltal. The clipped 1–32 cm lines match southwest maar ranges broadly, but the 64–256 cm loops turn northeast and leave 100 cm at Mönchhof outside 16 cm. The 32–256 cm lines crowd the vent and 1–16 cm spread northeast, where the 1 cm loop encloses three 0.5 cm ceilings. Check the Mönchhof section and compare the 1 cm boundary with the northeastern lake ceilings and off-frame beds at Rosenow and Horst.

### Direction and field support

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.233 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 526 km | 64.5° | 11/50 | 1/9 | 3 | 8 |
| 2 | 414 km | 66.0° | 15/37 | 0/8 | 2 | 0 |
| 4 | 319 km | 66.0° | 2/23 | 0/8 | 0 | 3 |
| 8 | 240 km | 67.5° | 3/19 | 0/7 | 2 | 0 |
| 16 | 175 km | 69.0° | 2/15 | 0/6 | 1 | 1 |
| 32 | 122 km | 69.0° | 2/13 | 0/6 | 1 | 1 |
| 64 | 76.9 km | 70.5° | 1/10 | 0/2 | 2 | 0 |
| 128 | 32.6 km | 75.0° | 1/8 | 0/2 | 1 | 0 |
| 256 | 12.1 km | 88.5° | 1/6 | 0/1 | 1 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 18.8 |
| Multi-segment exponential | 17.7 |
| Power law | 41.5 |
| Weibull | 17.4 |

The three continuations use 38 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 25.2 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Laacher See eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Thick proximal contours open into a northeast-trending field. The southwestern extent remains weakly constrained. With Plansee held out, the preserved-bed median is 0.165 cm and the probability of satisfying its 0.8 cm ceiling is 95.4%. [Plansee and the other interpreted ceilings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/laacher-see-audit-deletions.csv)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/laacher-see/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/laacher-see)
