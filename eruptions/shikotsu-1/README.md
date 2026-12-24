# Shikotsu caldera-forming eruption

**Eruption age** ca. 45–46 ka · **Mapped fallout** Spfa-1 pumice and ash fallout. [Dating reference](https://doi.org/10.1186/s40623-025-02255-0)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 292 observations · **181.4 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/shikotsu-1-field-review-reported.csv) · [Fitting CSV](../../data/inputs/shikotsu-1-field-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/shikotsu-1/provenance.json)

[Phase observations](../../data/inputs/shikotsu-1-phases.csv) · [294 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 12 partial, 282 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/shikotsu-1-expanded-reported.csv) · [Fitting CSV](../../data/inputs/shikotsu-1-expanded-fitting.csv) · [Phase assignments](../../data/audits/shikotsu-1/PHASES.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 292 observations · **181.9 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The expanded survey uses ≥360 cm at Opoppu and treats six measured basal packages as minima for the eruption. At C9001C, 4–24 cm brackets the relogged deposit. The map below retains the earlier constraints.

Pacific core MR99-K04 PC3 preserves 15 cm of Spfa-1 ash beyond the southeastern 8 cm contour. Near the vent, two 11 m sections also exceed the mapped thickness. Three thin Sea of Japan beds may come from co-ignimbrite ash. The northern thin flank contracts. Much of the southeastern reach still lies beyond the cores. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Shikotsu caldera-forming eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 8 cm outer contour encloses 278 of 292 accepted records. The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.1 km³ (0.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 721 cm 13.3 km from the vent at 111.0° clockwise from north. The nearest accepted site is 5.26 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 238 | 1.317 | 95.6% | 41 | 1.848 |
| Quadrants | 238 | 1.736 | 98.2% | 41 | 1.005 |
| Outer distance band | 67 | 1.763 | 94.0% | 1 | 4.937 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 181.4 | 152.6 | 1783 | 1783 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 112 and 303 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

Shikotsu’s VEI 7 eruption left metres of pumice in eastern Hokkaido and identifiable ash beds more than 1,000 km away in the Pacific. The deposit mapped here includes pumice and ash assigned to Spfa-1, including three thin Sea of Japan beds whose authors propose a co-ignimbrite origin. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Source and core audit](../../data/audits/shikotsu-1/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 292 | 238 | 41 | 5 | 8 |

The 398 source records include Gai et al.'s 7 cm NW Pacific NP02 bed at 220–227 cm below seafloor. The excavation and field-guide review recovers 10–40 cm at Kagawa, ≥2 m at Hamaatsuma, a 35 cm distal terrace bed at Shin-Yoshino and conditional ceilings from two scaled field-guide logs. Component thicknesses strengthen the Misawa and Opoppu minima. The seven Yamagata map corrections add two independently fitted sites and revise one fitted thickness. Thirteen further located records have archive predictions only. [Corrected map readings](../../data/audits/shikotsu-1/yamagata-review.md) · [Excavation and field-guide audit](../../data/audits/shikotsu-1/distal-review.md) · [Reported CSV](../../data/inputs/shikotsu-1-field-review-reported.csv) · [Fitting CSV](../../data/inputs/shikotsu-1-field-review-fitting.csv) · [Field audit](../../data/audits/shikotsu-1/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/README.md) | **238** | 154–385 | 140–849 | 1.266 | 95.0% |

The pointwise quartile and median thicknesses each integrate over Earth. The conditional interval uses coherent bulk-fallout volume draws. The table scores held-out point events, including fitted minima. Scored separately, the measured beds give a negative log score of 1.269 and 95.8% coverage of nominal 95% intervals. The 41 field minima have a separate one-sided negative log score of 1.772. [Volume and validation table](results/wrapped-volumes.csv) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Spfa-1 fallout at full-deposit, proximal and intermediate scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/deposit.png)

The 8 cm contour encloses 279 of 292 observations (95.5%). The 256 cm contour encloses the vent and 29 observations in one connected footprint. The northeast and east sectors contain 246 sites. One site lies west and one northwest. Offshore thickness between the Pacific cores still depends on continuation. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/median-grid.npz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/shikotsu-1/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The clipped 32–256 cm arcs open toward metre-scale beds east of the lake, with little control to the west. The 8–32 cm arcs leave the frame to the southeast and dense eastern stations obscure parts of the closed 64–256 cm loops. The 32–256 cm lines crowd Hokkaido while cores southeast of Japan record 28 cm outside 16 cm at PC2 and 15 cm outside 8 cm at PC3. Compare the 8–32 cm outlines with the existing four-core omission and check the 28 and 7 cm Pacific beds separately.

### Direction and field support

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.06 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.06e+03 km | 112.5° | 3/223 | 0/41 | 7 | 0 |
| 16 | 636 km | 112.5° | 7/183 | 0/40 | 33 | 1 |
| 32 | 324 km | 112.5° | 2/147 | 0/38 | 44 | 2 |
| 64 | 142 km | 112.5° | 5/104 | 0/37 | 11 | 0 |
| 128 | 77.7 km | 112.5° | 30/85 | 4/27 | 10 | 0 |
| 256 | 46.6 km | 111.0° | 34/51 | 8/18 | 0 | 2 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Spfa-1 thickness versus square root of area with the three extrapolations to the area of Earth](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 238 |
| Multi-segment exponential | 181 |
| Power law | 1,961 |
| Weibull | 1,961 |

The three extrapolations share 24 contour ranks. The Weibull scale is unidentified and the fit follows the power-law limit. Each assigns 1,866 km³ beyond the outer fitted rank and diverges on the infinite plane. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Yamamoto’s dispersal simulations estimated 200–240 km³ of bulk fall deposit from the field thicknesses and grain sizes, using a bulk density of 500 kg/m³. That published range gives an independent method comparison with the 238 km³ wrapped estimate. [GSJ Open-File 632, Table 3.9 and discussion](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf)

## Sensitivity to field decisions

The principal median map integrates to 237.6 km³. Withholding NP02 alone gives 261.8 km³, while dropping NP02 and the three far-Pacific Mirai stations together gives 96.0 km³. Omitting all 59 Yamagata map additions gives 269.1 km³. Removing both field-guide ceilings gives 237.3 km³. Substituting the newly identified 35 cm map point for the nearby GSJ reading gives 237.7 km³. The sensitivity table includes predictions at all seven reviewed map positions. [NP02 core study](https://doi.org/10.1029/2021JB022068) · [Evidence refits](../../data/audits/shikotsu-1/wrapped-sensitivity.csv) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/shikotsu-1/results/wrapped-angular-covariance/archive-probes.json)
