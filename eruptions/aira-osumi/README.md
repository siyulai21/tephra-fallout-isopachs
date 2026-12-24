# Aira caldera-forming eruption

**Eruption age** ca. 30 ka · **Mapped fallout** Ōsumi Plinian pumice fall. [Dating reference](https://doi.org/10.1029/2019GC008874)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 178 observations · **30.92 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/aira-osumi-field-review-reported.csv) · [Fitting CSV](../../data/inputs/aira-osumi-field-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/aira-osumi/provenance.json)

[Phase observations](../../data/inputs/aira-osumi-phases.csv) · [214 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 25 complete, 173 partial, 16 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/aira-osumi-expanded-reported.csv) · [Fitting CSV](../../data/inputs/aira-osumi-expanded-fitting.csv) · [Phase assignments](../../data/audits/aira-osumi/PHASES.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 197 observations · **280 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The expanded survey includes late ash and 157 minima. Its 95% intervals cover just two of 24 measured distal beds. The map and scores below cover only the 178 Ōsumi pumice observations.

Two outcrops southeast of the vent preserve at least 40 m of Ōsumi pumice each. The map gives only 5.0 and 6.1 m there. The thin offshore margins remain uncertain. The separate expanded survey includes the later co-ignimbrite ash and marine beds. This map covers only the opening pumice. Without continued axial support, the added flank rule stays inactive.

![Aira caldera-forming eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 4 cm outer contour encloses 162 of 178 accepted records. The largest gap between station bearings spans 38.8° clockwise from 243.2°. It accounts for **0.134 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 960 cm 17.1 km from the vent at 112.5° clockwise from north. The nearest accepted site is 3.36 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 136 | 1.173 | 95.9% | 17 | 0.688 |
| Quadrants | 136 | 1.216 | 98.6% | 17 | 0.893 |
| Outer distance band | 34 | 1.210 | 97.1% | 2 | 0.846 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 30.92 | 25.09 | 51.91 | 24.5 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 23.2 and 44.9 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The opening fall of Aira’s VEI 7 eruption left at least 40 m of pumice at two outcrops in southern Kyushu. At Eguchihama on the opposite coast the bed is 2 cm thick. This reconstruction follows the opening fall from the inferred vent near present Sakurajima. The later Aira-Tn ash and the eruption’s pyroclastic flows are separate deposits. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Field and map audit](../../data/audits/aira-osumi/README.md)

[Kawai and Miyake’s Table 1](../../comparisons/phase-fields/sources/README.md#aira) gives later AT3 and AT4 thicknesses at 17 of 24 stations. At Nitta (09), only the 5 cm opening bed enters this fit. Adding the later 20, 25 and 25 cm would require checking their origin and the possible duplicate R021.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 178 | 136 | 17 | 23 | 2 |

The 499 source entries include a phase-resolved 2 cm bed at Uwa, a 5 mm lens in Wakasa Bay, basal opening glass in Lake Suigetsu, and a provisional 3–5 mm bed at Hikone. The lens and lake package supply conditional upper bounds. A separate 10.25 m core through the buried Kasanohara pumice supplies both contacts. Four additional archive records have predictions only. [Field interpretations and source sections](../../data/audits/aira-osumi/distal-review.md) · [Reported CSV](../../data/inputs/aira-osumi-field-review-reported.csv) · [Fitting CSV](../../data/inputs/aira-osumi-field-review-fitting.csv) · [Field audit](../../data/audits/aira-osumi/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/README.md) | **30.6** | 24.7–40.3 | 25.7–74 | 1.151 | 90.2% |

The quartile maps and median integrate over Earth. The conditional interval uses coherent draws of bulk pumice-fall volume. The table scores held-out point events, including fitted minima. Scored separately, the measured beds give a negative log score of 1.177 and 91.7% coverage of nominal 95% intervals. The 17 field minima have a one-sided negative log score of 0.674. [Volume and validation table](results/wrapped-volumes.csv) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Ōsumi pumice fall at full-deposit, proximal and intermediate scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/deposit.png)

The 4 cm contour encloses 162 of 178 observations (91.0%). The 128 cm contour encloses the vent and 89 observations in one footprint. The thinner distal beds extend through Shikoku to Honshu. Their positions and field readings are visible in the observation atlas even outside the 4 cm contour. Only five sites sample the west and northwest sectors combined. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/median-grid.npz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/support.json.gz) · [Coverage](../../data/audits/aira-osumi/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The cropped 8–128 cm arcs follow westward thinning, but two southeastern sites with at least 40 m have mapped medians near 5–6 m. The 128 cm loop follows thick Ōsumi beds, but the cropped 4–64 cm arcs place Sadowara’s 5 cm maximum inside 16 cm. Island beds constrain the southern side of the 4–128 cm loops, but the 4 cm tip east-southeast lies 189 km from the nearest station. Check the east-southeast reach against marine cores that distinguish opening pumice from later Aira ash.

### Direction and field support

The largest gap between station bearings spans 38.8° clockwise from 243.2°. It accounts for **0.131 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 248 km | 105.0° | 1/129 | 0/17 | 0 | 0 |
| 8 | 198 km | 108.0° | 0/120 | 0/17 | 4 | 1 |
| 16 | 157 km | 109.5° | 4/114 | 0/17 | 5 | 1 |
| 32 | 124 km | 111.0° | 3/96 | 0/17 | 3 | 1 |
| 64 | 96.5 km | 112.5° | 11/83 | 0/17 | 3 | 1 |
| 128 | 73.4 km | 114.0° | 10/62 | 0/14 | 5 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Thickness versus square root of area for the Ōsumi fall, including extrapolation to the area of Earth](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 30.6 |
| Multi-segment exponential | 25.1 |
| Power law | 51.9 |
| Weibull | 24.5 |

The three extrapolations use 27 contour ranks. The power law assigns 29.6 km³ beyond its outer fitted rank and diverges on an infinite plane. GSJ reports an earlier field estimate of 98 km³ for Ōsumi fallout. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [GSJ field estimate](https://gbank.gsj.jp/volcano/lvi/aira/)

## Sensitivity to field decisions

Omitting the tentative Hikone correlation gives 28.8 km³. Omitting the Uwa, Wakasa, SG06 and Hikone observations together gives 29.1 km³. Removing all four Nagaoka regional readings gives 31.7 km³. Omitting the 15 Kasanohara contact ceilings gives 31.0 km³. Omitting both historical Uchinoura roadcut proxies gives 31.3 km³. [Evidence refits and local predictions](../../data/audits/aira-osumi/wrapped-sensitivity.csv) · [Field audit](../../data/audits/aira-osumi/distal-review.md) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aira-osumi/results/wrapped-angular-covariance/archive-probes.json)
