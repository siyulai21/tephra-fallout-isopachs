# Mount Tambora eruption

**Eruption age** April 1815 CE · **Mapped fallout** Preserved fallout sequence including basal F-1. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=264040)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 68 observations · **60.91 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/tambora-1815-reported.csv) · [Fitting CSV](../../data/inputs/tambora-1815-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/tambora-1815/sequence/provenance.json)

[Phase observations](../../data/inputs/tambora-phases.csv) · [143 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 127 partial, 16 unknown

The 2 cm line extends about 607 km west. Partial sections and historical accounts provide little control on the broad offshore flanks. With the outer band withheld, all 51 training records are minima. Basal F-1 may predate April and some late ash is missing. Substituting just the 1 cm Sanggar F-6 bed for nearby SC62 in an earlier sensitivity test cuts outer coverage from 11/12 to 1/12. The estimate remains provisional. Measured geographic loss rises from 1.409 to 1.618 with flank thinning. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Mount Tambora eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 67 of 68 accepted records. The largest gap between station bearings spans 50.8° clockwise from 162.7°. It accounts for **6.56 km³ (10.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 22.5 cm at the vent. The nearest accepted site is 6.49 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 2 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 12 | 1.618 | 100.0% | 55 | 0.763 |
| Quadrants | 12 | 1.646 | 100.0% | 55 | 0.696 |
| Outer distance band | 12 | 3.425 | 83.3% | 4 | 1.642 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 60.91 | 44.52 | 1095 | 36.67 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 32.7 and 116 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

**The reconstructed deposit extends farthest west. Its thickness is poorly constrained both near the vent and offshore.** The median map integrates to **52.16 km³** of bulk fallout. It falls below 29 recorded minima, and half of its volume lies outside the survey hull. With all outer sites withheld, the nominal 95% predictive intervals cover just 6 of 12 measured beds. Treat the reconstruction as provisional.

[Field audit](../../data/audits/tambora-1815/sequence/README.md) · [Layer table](../../data/audits/tambora-1815/sequence/phase-register.csv) · [Locality ledger](../../data/audits/tambora-1815/sequence/localities.csv) · [Accompanying release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/artifacts-tambora-1815)

## Principal thickness dataset

| Accepted observations | Measured depths | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 68 | 12 | 55 | 0 | 1 |

[Reported CSV](../../data/inputs/tambora-1815-reported.csv) · [Fitting CSV](../../data/inputs/tambora-1815-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Other localities](../../data/audits/tambora-1815/sequence/archive-sites.json)

[Sigurdsson & Carey (1989)](https://doi.org/10.1007/BF01073515) give **122 station readings for F-1 through F-4**. Matching their [labels](../../data/sources/tambora-1815/phase-labels.csv) across the four maps yields 50 positions. Sum only disjoint falls with a common position. At Tandjung Sarokaja, 6.8 cm across F-2 to F-4 and 20 cm of F-5 yield a 26.8 cm minimum. At Gambah, use the 46 cm column in place of one 4 cm layer. Add three [Suhendro sections](https://doi.org/10.1007/s00445-021-01484-x), Museum Gully, eight historical localities and six marine cores. Currents, surge thickness and generic dust descriptions receive no fitted depths.

F-1 could predate April. Erosion can remove early material, and late fine fallout is rarely measured separately. Core thicknesses assume event attribution and primary deposition. The fit uses one cumulative field with minima at their reported depths. Unobserved phases remain unknown. The field is neither an estimate for each phase nor a guaranteed lower bound.

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/README.md) | **52.16** | 34.12–81.95 | 35.85–146.20 | 1.311 | 94.0% |

The pointwise quartile maps and median use the same whole-Earth integral. The interval uses coherent deposit draws conditional on this model and evidence. It excludes uncertainty in layer matching, historical units, transport, date and preservation. The supplied 26-point edition integrated to 118.93 km³. Changing inputs and survey extent together prevents attributing the difference to a single correction. Omitting all 50 mapped sites from the new edition gives 63.42 km³. A stricter April selection gives 52.14 km³.

| Held-out design | Measured beds | Negative log score ↓ | 95% coverage | Minima | Exceedance score ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 12 | 1.310 | 100% | 55 | 0.691 |
| Quadrants | 12 | 1.415 | 100% | 55 | 0.664 |
| Outer distance band | 12 | 3.837 | 50% | 4 | 1.948 |

These [field scores](../../comparisons/field-validation.csv) weight populated folds equally and score each minimum as a one-sided event. The fit report above treats minima as points. All twelve measured depths fall in the outer band. Withholding it leaves only partial sections for training. All twelve exceed their forecast medians. Six exceed the 97.5th percentile, including four 2-inch Java and Madura accounts, Makassar and G6.5. Three of those Java reports share one letter. Geographic interpolation therefore gives weak guidance on distal extrapolation.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Tambora 1815 median isopachs from 2 to 16 cm with observations at full, proximal and intermediate scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/deposit.png)

The 2 cm outer isopach encloses 67 of 68 records. The 16 cm innermost level encloses the vent and 46 modeled records in one connected footprint. Circles show measurements and fitted minima. The square marks a range. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/deposit.json)

**Geological review. Provisional. The map smooths the thick proximal beds and spreads widely offshore.** The four contours are nested and smooth, without isolated islands or secondary maxima. At full scale the 2 and 4 cm arcs extend farthest toward Java. They look overly rounded offshore. The 2 cm arc reaches 322 km south and 260 km east with little evidence that far along those bearings. Sparse sampling alone cannot identify upwind. The 4 cm line misses four measured beds. The 8 cm line misses G6.5 and falls well short of the Banjuwangi range. At intermediate scale, the 16 cm lobe turns tightly around the vent and expands over the sea west of the peninsula. The proximal enlargement shows the sharp contrast with the eastern coast but much too little distinction among the western sites. The vent maximum of 22.5 cm cannot represent the 61–65 cm minima at SC38 and Oi Bura. No 32 cm contour forms. A westward trend is credible. Its precise width and the flattening of the proximal field remain unresolved.

### Direction and field support

The largest gap between station bearings spans 50.8° clockwise from 162.7°. It accounts for **5.15 km³ (9.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 605 km | 267.0° | 0/12 | 0/53 | 0 | 0 |
| 4 | 465 km | 268.5° | 4/8 | 0/52 | 1 | 0 |
| 8 | 337 km | 268.5° | 1/3 | 0/43 | 0 | 1 |
| 16 | 197 km | 270.0° | 1/2 | 0/29 | 0 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 52.16 |
| Multi-segment exponential | 44.36 |
| Power law | 1,090.83 |
| Weibull | 36.52 |

The three continuations share seven ranks from 16 to 5.66 cm selected by majority perimeter coverage. All keep 22.79 km³ inside the outer anchor. Beyond it, the direct map contributes **29.37 km³**, compared with 21.57 for the exponential and 13.73 for the Weibull. The simpler exponential therefore assigns 7.80 km³ less on this same contour set. The finite-Earth power law adds 1,068 km³ and diverges on an infinite plane. Reject it as a physical estimate. These comparisons use the reconstructed contours and offer no independent validation.

[Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness against square root of enclosed area and four integrated volumes](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

**Historical accounts have the most leverage among the source groups tested.** Withhold the four localities linked to the Besuki letter and the integral falls to 40.90 km³. Omit the timed Gresik minimum instead and it rises to 62.56 km³. Omitting both new offshore cores raises it to 58.22 km³. Reversing the four disputed map ties gives 51.87 km³. These are separate [sensitivity tests](../../data/audits/tambora-1815/sequence/README.md#sensitivity-of-the-refit), each changing the training data.

The [spatial breakdown](../../comparisons/survey-extent.csv) places 26.14 km³ beyond the convex hull and 12.89 km³ beyond the farthest site. Locations with less than 1 cm account for 13.07 km³. Those categories overlap. The historical dust reports at Bengkulu, Brunei and Banda and the Ternate non-detection remain useful qualitative checks without numerical limits.

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/archive-probes.json) · [Supplied survey review](../../data/audits/tambora-1815/README.md) · [Previous publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/94afb26e94bf48daa4464db318cc2af074f64b4a/eruptions/tambora)
