# Youngest Toba Tuff eruption (YTT)

**Eruption age** 73.88 ± 0.32 ka · **Mapped fallout** Primary YTT airfall. [Dating reference](https://doi.org/10.1073/pnas.1208178109)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 109 observations · **1718 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/ytt-marine-reported.csv) · [Fitting CSV](../../data/inputs/ytt-marine-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/YTT/marine-provenance.json) · [Field audit and sensitivity](../../data/audits/YTT/marine.md)

[Phase observations](../../data/inputs/ytt-phases.csv) · [116 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 76 complete, 40 partial

The 1 cm contour encloses 98 of 109 sites. The median at U1444A (5.74 cm) lies in its 5–6 cm range. At U1453A the median (10.31 cm) falls below the 13–14 cm range, with possible disturbance at the base. Only four of seven outer measurements fall in the 95% prediction intervals. The 0.1 cm Lake Malawi ceiling depends on a shard transfer. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 98/109 records.**

![Youngest Toba Tuff eruption (YTT) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 98 of 109 accepted records. The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **250 km³ (14.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 358 cm 5.38 km from the vent at 13.5° clockwise from north. The nearest accepted site is 33 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.845 | 87.6% | 3 | 0.935 |
| Quadrants | 69 | 1.940 | 98.8% | 3 | 1.274 |
| Outer distance band | 7 | 2.300 | 57.1% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 1718 | 1585 | 2330 | 1647 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.05e+03 and 2.85e+03 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The second review retains 109 observations from 257 reviewed site, sample and comparison records. Haranggaol contributes a minimum of 250 cm. The central Lake Malawi core supplies a conditional 0.1 cm ceiling based on same-core shard counts. [Lake Malawi profile and transfer assumptions](../../data/audits/YTT/second-review/malawi-profile.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 109 | 71 | 3 | 19 | 16 |

[Reported CSV](../../data/eruptions/YTT_second_review.csv) · [Fitting CSV](../../data/eruptions/YTT_second_review_minimum_fit.csv) · [Field audit](../../data/audits/YTT/second-review/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/README.md) | **1,703** | 1,150–2,531 | 1,249–3,364 | 1.619 | 90.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Youngest Toba Tuff eruption (YTT). Solid median isopachs for 73.88 ± 0.32 ka at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 98 of 109 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 256 cm innermost level encloses the vent and 1 modeled record in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The 256 cm loop surrounds Lake Toba and 128 cm clips the southern corners, with only Haranggaol’s 250 cm minimum in view. Inside clipped 8–16 cm arcs the 32–256 cm loops look smooth, yet BAR94-25 northwest of Toba records 8–9 cm against 44 cm mapped. The 1–16 cm ovals extend northwest, but 10–12 cm at Tejpur and Morgaon fall outside 2 cm while 32–256 cm crowd Sumatra. Compare the Indian beds and western ocean cores by region and test whether the northern 1 cm limit shifts with those groups.

### Direction and field support

The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **246 km³ (14.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.63e+03 km | 310.5° | 0/69 | 0/3 | 0 | 1 |
| 2 | 2.93e+03 km | 310.5° | 7/68 | 0/3 | 1 | 3 |
| 4 | 2.29e+03 km | 309.0° | 26/54 | 1/3 | 4 | 5 |
| 8 | 1.72e+03 km | 309.0° | 17/34 | 0/2 | 6 | 2 |
| 16 | 1.21e+03 km | 309.0° | 5/11 | 0/2 | 3 | 2 |
| 32 | 755 km | 310.5° | 0/1 | 0/2 | 4 | 2 |
| 64 | 430 km | 312.0° | — | 0/1 | 0 | 0 |
| 128 | 239 km | 316.5° | — | 0/1 | 0 | 0 |
| 256 | 91.7 km | 331.5° | — | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 1,703 |
| Multi-segment exponential | 1,585 |
| Power law | 2,331 |
| Weibull | 1,647 |

The three continuations use 18 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 983 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Youngest Toba Tuff eruption (YTT). Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal contours follow the lake axis and the southwestern contours broaden around the marine sections. The due-north sector has no quantitative locality. The thin northern margin and integrated distal volume depend on extrapolation.

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/ytt)
