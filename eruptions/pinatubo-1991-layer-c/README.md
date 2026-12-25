# Mount Pinatubo climactic eruption

**Eruption age** 15 June 1991 CE · **Mapped fallout** Climactic Layer C airfall. [Dating reference](https://pubs.usgs.gov/pinatubo/paladio/index.html)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 235 observations · **5.487 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-reported.csv) · [Fitting CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Pinatubo-1991/reaudit/provenance.json)

[Phase observations](../../data/inputs/pinatubo-1991-layer-c-phases.csv) · [363 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 42 complete, 321 partial

**Expanded field survey** · [Reported CSV](../../data/inputs/pinatubo-1991-layer-c-expanded-reported.csv) · [Fitting CSV](../../data/inputs/pinatubo-1991-layer-c-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/Pinatubo-1991/PHASES.md)

The 1 cm lobe extends west over the South China Sea. East of the vent, the 17.5 cm bed at P7-103 lies outside the 8 cm contour. The 95% prediction intervals covered 15 of 26 withheld distal measurements of Layer C. The small inner high southwest of the vent remains distinct from the vent. The separate A–D survey uses 296 minima at 335 positions. Its 7.503 km³ median field covers 9 of 18 outer measurements and misses 102 of 119 minima at 8 cm. The two volumes have different targets. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 207/235 records.**

![Mount Pinatubo climactic eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 207 of 235 accepted records. The largest gap between station bearings spans 31.3° clockwise from 312.0°. It accounts for **0.106 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 16 cm 11.6 km from the vent at 228.0° clockwise from north. The nearest accepted site is 2.16 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 147 | 0.664 | 97.3% | 31 | 0.409 |
| Quadrants | 147 | 0.653 | 98.2% | 31 | 0.346 |
| Outer distance band | 26 | 2.682 | 57.7% | 3 | 2.252 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 5.487 | 5.215 | 40.06 | 5.054 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.15 and 7.43 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

This case follows the climactic Layer C fall, from measured sections in Luzon to thicknesses and bounds in the South China Sea. The closest accepted thickness is 26 cm at a site 8.7 km southwest of the vent.

**How complete is Layer C?** Only four of [52 linked markers](../../comparisons/phase-fields/sources/README.md#pinatubo) have positive A, B, C1 and C2 readings from the same survey season. None of the four has a verified D reading. Offshore, a bulk bed can include ash of uncertain phase. At [SO-132-13](../../comparisons/phase-fields/distal/READINGS.md) the authors report 31 mm of bulk ash and just 1 mm of basal unit I. The fit uses the bulk bed once.

The 235 records include 43 offshore reports. [Omitting four indirect reports](../../data/audits/Pinatubo-1991/reaudit/README.md#which-offshore-records-affect-the-reconstruction) in a sensitivity test lowered the integral of the median map from 5.42 to 4.73 km³. That contrast measures dependence on those readings. It cannot separate the phases.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 235 | 147 | 31 | 39 | 18 |

[Reported CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-reported.csv) · [Fitting CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-fitting.csv) · [Field audit](../../data/audits/Pinatubo-1991/reaudit/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/README.md) | **5.42** | 4.32–6.94 | 4.52–8.41 | 0.968 | 94.9% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Pinatubo climactic eruption. Solid median isopachs for 15 June 1991 CE at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 207 of 235 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 8 cm innermost level encloses the vent and 78 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/deposit.json)

The nearest station lies outside the high contours around the vent. The local direction rule retains the existing field here. The closest 13 cm crossing is 4.25 km away, compared with 2.61 km for the experimental tilt. These diagnostic levels exceed the 8 cm publication limit. [Compare the 12–14 cm contours](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/local-direction/README.md#pinatubo)

**Geological review. Defer interpreting the affected feature.** The cropped 4 and 8 cm arcs curve around the northeast flank, but the 8 cm line leaves several eastern 15–18 cm beds outside. The 8 cm loop closes offshore southwest near an 8.5–9 cm core, while the 1–4 cm arcs continue beyond the western and southern edges. The westward 1–8 cm fan misses a 3.1–3.4 cm interval just outside the 1 cm line 438 km west and a 1.3–1.6 cm bed off-panel 533 km west. Check how much of the western SO-140-04 and SO-132-07 beds belongs to Layer C and compare the eastern 8 cm boundary with complete sections.

### Direction and field support

The largest gap between station bearings spans 31.3° clockwise from 312.0°. It accounts for **0.118 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 457 km | 259.5° | 1/136 | 0/31 | 1 | 3 |
| 2 | 335 km | 256.5° | 6/127 | 2/30 | 3 | 2 |
| 4 | 207 km | 250.5° | 19/113 | 2/22 | 2 | 0 |
| 8 | 78.7 km | 238.5° | 21/79 | 5/12 | 0 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 5.42 |
| Multi-segment exponential | 5.24 |
| Power law | 40.4 |
| Weibull | 5.08 |

The three continuations use 23 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 35.8 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Pinatubo climactic eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The revised median stays above 13 cm along the first 6 km due west of the vent. The proximal shape there is conditional on the extrapolation across the gap in observations. [Sampled westward transect](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/source-transects.csv)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/pinatubo-1991-layer-c/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/pinatubo-1991-layer-c)
