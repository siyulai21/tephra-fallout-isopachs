# Sakurajima Satsuma eruption

**Eruption age** 12.8 cal ka BP · **Mapped fallout** Combined primary airfall of Satsuma Tephra (P14). [Dating reference](https://doi.org/10.3389/feart.2022.988373)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 57 observations · **7.93 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/sakurajima-satsuma-p14-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-satsuma-p14-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Sakurajima-Satsuma/provenance.json)

[Phase observations](../../data/inputs/sakurajima-satsuma-phases.csv) · [77 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 12 complete, 4 partial, 61 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/sakurajima-satsuma-expanded-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-satsuma-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/Sakurajima-Satsuma/PHASES.md)

The 77-site edition supersedes the mixed 95 cm at Loc. 2 with 19.2–32.7 cm of preserved fall and restores three reported ranges. The 57-site map below retains the earlier readings.

The southern 8 cm lobe extends toward an incomplete section about 120 km from the vent with at least 10 cm of P14. A western core records only 0.8 cm. The thin offshore margin is weakly constrained.

![Sakurajima Satsuma eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 8 cm outer contour encloses 52 of 57 accepted records. The largest gap between station bearings spans 41.4° clockwise from 326.6°. It accounts for **0.601 km³ (7.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 68.9 cm at the vent. The nearest accepted site is 9.09 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 50 | 1.064 | 100.0% | 5 | 0.540 |
| Quadrants | 50 | 1.193 | 98.5% | 5 | 0.734 |
| Outer distance band | 11 | 1.250 | 100.0% | 3 | 0.766 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 7.93 | 5.474 | 685.4 | 4.844 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.74 and 14.7 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The P14 survey combines outcrop, excavation and core records. Five incomplete sections enter at their reported minima, including three beyond 25 km.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 57 | 50 | 5 | 2 | 0 |

[Reported CSV](../../data/inputs/sakurajima-satsuma-p14-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-satsuma-p14-fitting.csv) · [Field audit](../../data/audits/Sakurajima-Satsuma/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/README.md) | **7.21** | 5.06–11.1 | 5.29–44.1 | 0.962 | 100.0% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Sakurajima Satsuma eruption. Solid median isopachs for 12.8 cal ka BP at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/deposit.png)

The 8 cm outer isopach encloses 52 of 57 modeled records. The 32 cm innermost level encloses the vent and 10 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/deposit.json)

**Geological review. Use this feature with caution.** Only the northern corners show 16 cm and the 32 cm arc clips the south edge after passing eastern beds of 14–50 cm. The 32 cm loop closes in the bay while the 8 and 16 cm arcs leave the frame southward across a sampling gap. Tanegashima supports the southern 8 cm reach, though the map gives 9 cm at a 15 cm minimum and the western 8–32 cm arcs have few checks. Withhold Tanegashima as a group and compare the southern 8 and 16 cm limits.

### Direction and field support

The largest gap between station bearings spans 41.4° clockwise from 326.6°. It accounts for **0.477 km³ (6.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 123 km | 163.5° | 0/44 | 0/4 | 2 | 0 |
| 16 | 78 km | 165.0° | 3/32 | — | 8 | 0 |
| 32 | 33.2 km | 169.5° | 7/15 | — | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 7.21 |
| Multi-segment exponential | 5.56 |
| Power law | 699 |
| Weibull | 4.93 |

The three continuations use 9 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 696 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima Satsuma eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal contours have a steeper northwest edge. The intermediate and outer curves open southeastwards. Offshore sectors between the measured and bounded stations depend on the fitted continuation.

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-satsuma/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-satsuma)
