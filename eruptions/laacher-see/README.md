# Laacher See eruption

**Eruption age** 13,006 ± 9 cal yr BP · **Mapped fallout** Lower, middle and upper Laacher See Tephra airfall. [Dating reference](https://doi.org/10.1038/s41586-021-03608-x)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 149 observations · **18.64 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/laacher-see-second-review-reported.csv) · [Fitting CSV](../../data/inputs/laacher-see-second-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Laacher-See/second-review/provenance.json)

[Phase observations](../../data/inputs/laacher-see-phases.csv) · [150 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 5 complete, 10 partial, 135 unknown

The northeastern 1 cm lobe falls short of the 2 cm bed at Horst and the 1 cm bed at Herthamoor. Farther southeast, the 100 cm section at Mönchhof lies outside the 16 cm line. One smooth surface combines three fall units. The western edge tightens at intermediate distances. Both broad distal lobes persist. Measured geographic loss rises from 1.661 to 1.885. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 84/149 records.**

![Laacher See eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 84 of 149 accepted records. The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.234 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 546 cm at the vent. The nearest accepted site is 2.36 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 79 | 1.885 | 97.5% | 9 | 0.678 |
| Quadrants | 79 | 1.813 | 96.6% | 9 | 1.280 |
| Outer distance band | 15 | 1.613 | 86.7% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 18.64 | 17.43 | 40.49 | 17.22 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 12.4 and 28.8 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The eruption dispersed ash from the East Eifel. The second review reconciles LSTbase entries with primary section and core logs across central and northern Europe.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 149 | 79 | 9 | 8 | 53 |

[Reported CSV](../../data/inputs/laacher-see-second-review-reported.csv) · [Fitting CSV](../../data/inputs/laacher-see-second-review-fitting.csv) · [Field audit](../../data/audits/Laacher-See/second-review/README.md) · [Observation atlas and site index](observations/README.md)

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
