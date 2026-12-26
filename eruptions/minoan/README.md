# Minoan eruption of Santorini (Thera)

**Eruption age** 17th–16th century BCE · **Mapped fallout** Plinian and co-ignimbrite airfall. [Dating reference](https://doi.org/10.1371/journal.pone.0274835)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 168 observations · **34.11 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/minoan-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/minoan-occurrence-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Minoan/occurrence-review/marine-provenance.json) · [Field audit and sensitivity](../../data/audits/Minoan/occurrence-review/README.md)

[Phase observations](../../data/inputs/minoan-phases.csv) · [195 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 103 complete, 92 partial

The 2 cm contour encloses 154 of 168 sites, extending far east across the Aegean. Corrected Vema positions leave large local mismatches. V10-50 has 196 cm against a 14 cm median, and V10-58 has at least 59 cm against 11.4 cm. Local redistribution remains possible. Outer intervals cover 30 of 31 measurements.

![Minoan eruption of Santorini (Thera) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 154 of 168 accepted records. The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **0.576 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 210 cm 1.79 km from the vent at 97.5° clockwise from north. The nearest accepted site is 1.3 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.572 | 93.6% | 63 | 2.490 |
| Quadrants | 89 | 1.667 | 92.6% | 63 | 3.269 |
| Outer distance band | 31 | 1.672 | 96.8% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 34.11 | 29.52 | 820.7 | 31.52 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 23.8 and 51.9 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The principal dataset includes the measured pumice-fall sections on Santorini and Therasia, marine ash beds, lake cores and archaeological deposits. The model estimates their combined fallout. Some sites preserve only the Plinian component. Recovered phase thickness at those sites sets a reported minimum on the combined deposit. [Field and core audit](../../data/audits/Minoan/occurrence-review/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 168 | 89 | 63 | 4 | 12 |

[Reported CSV](../../data/eruptions/Minoan_occurrence_review.csv) · [Fitting CSV](../../data/eruptions/Minoan_occurrence_review_fit.csv) · [249 locality decisions](../../data/audits/Minoan/occurrence-review/localities.csv) · [Current observation atlas](observations/README.md)

Of the 48 sites in Bond and Sparks’ Figure 1b, 46 enter the fit. Two deposits thickened by downslope movement remain documented as phase-specific accumulations. At Akrotiri the fall has a 120 cm minimum with local thickening against walls. At Megalochori about 250 cm of basal fall lies beneath about 7 m of later deposits. [Numbered original map and close-ups](../../data/audits/Minoan/occurrence-review/bond-1976/README.md) · [Santorini and Therasia observation map](observations/near-vent.png)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/README.md) | **32.3** | 24.8–44.1 | 25.9–68.4 | 2.191 | 79.0% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional 95% interval uses coherent whole-deposit draws. Geographic coverage is the average across four held-out regions for point observations, including fitted minima. Two folds cover only 54% and 65% of their point values at nominal 95%. The preceding 101-observation fit had 94.0% coverage on its own folds. The wider site inventory exposes substantial regional prediction error. Measured beds alone have 93.6% coverage. [Separate scores for measured beds and reported minima](../../comparisons/field-validation.csv) [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Combined Minoan fallout at full-deposit, proximal and intermediate scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/deposit.png)

The 2 cm outer isopach encloses 154 of 168 modeled records. The 128 cm innermost level encloses the vent and 10 modeled records in one connected footprint. The proximal panel extends 15 km from the vent in each direction and shows the full Santorini caldera, Therasia and the Kameni islands. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/deposit.json)

The nearby survey resolves a thicker eastern and southeastern sector. At 6 km, the primary median is 131 cm toward 120° and 31 cm toward 300°. The maximum on this ring is at 109°. All 49 inner observations are reported minima. Even the directional fit misses high readings, and the contrast depends on the Bond and Sparks survey. Farther out, the 16 cm waist disappears while the western 2 cm reach expands from 142 to 170 km. [Matched maps and sector tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/local-direction/README.md#minoan) · [Preceding fit to the same 168 sites](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4466be6befe44652a3c1661bf16e89b79f32297e/eruptions/minoan)

**Geological review. Defer interpreting the affected feature.** The 16–32 cm arcs leave the frame and the 64–128 cm loops reflect thicker eastern fallout, but the 250 cm minimum at Megalochori lies outside 128 cm. The 32–128 cm loops crowd the caldera while 4–16 cm extend off frame, leaving the 122 cm bed at TR172-1 south of 8 cm. The 16–128 cm loops exclude the 196 cm V10-50 bed east-southeast of Santorini and 2–8 cm widen toward an unsampled 2 cm tip 668 km east. Compare TR172-1 and V10-50 with nearby core logs for evidence of separate fallout phases or local sediment concentration.

### Direction and field support

The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **0.551 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 669 km | 84.0° | 4/76 | 0/63 | 5 | 0 |
| 4 | 515 km | 84.0° | 4/63 | 0/61 | 10 | 1 |
| 8 | 364 km | 84.0° | 10/48 | 1/56 | 10 | 2 |
| 16 | 147 km | 88.5° | 17/25 | 2/54 | 6 | 2 |
| 32 | 27.7 km | 93.0° | 11/11 | 3/44 | 0 | 1 |
| 64 | 13 km | 100.5° | 2/2 | 1/34 | 0 | 0 |
| 128 | 6.32 km | 109.5° | 1/1 | 16/26 | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 32.3 |
| Multi-segment exponential | 29.5 |
| Power law | 819 |
| Weibull | 31.7 |

The three continuations use 27 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 796 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness against square root of area with fitted laws and extrapolations](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Withholding Bond and Sparks’ 46 accepted sites changes the median at the independent Phira quarry location from 169 to 109 cm and the whole-Earth median integral from 32.30 to 30.95 km³. Omitting 21 qualified records across the footprint lowers it to 27.95 km³. [All six fits and named site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/minoan-occurrences/README.md) · [Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/support.json.gz)

The separate [precursor register](../../data/audits/Minoan/occurrence-review/precursor/README.md) covers four early pulses, including reported thickness classes, non-detections and overlapping quarry sections. The archive retains marine gravity-current units, archaeological or wave-transported pumice, unbounded shard occurrences and surveyed negative reports. The 81 archive entries have model predictions at their recorded positions. [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/minoan/results/wrapped-angular-covariance/archive-probes.json) · [Previous 101-site release and maps](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b36654ef2b57606e706f572c291f545ba75ade28/eruptions/minoan)
