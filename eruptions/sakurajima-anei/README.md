# Sakurajima An-ei eruption

**Eruption age** 1779–1782 CE · **Mapped fallout** P2 airfall · 101 sites including four mapped soil pits and the Akechi range. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei/Single) · **0.3912 km³** · 101 sections, including 92 complete logs and 9 lower bounds. The segmented exponential beyond 2.97 cm contributes 30.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 84 / 84 | 1.272 | 1.332 |
| Spatial blocks · minimum | 9 / 9 | 1.333 | 1.326 |
| Spatial blocks · range | 7 / 7 | 2.588 | 2.513 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 18 / 18 | 2.547 | 2.533 |
| Outer quarter · minimum | 4 / 4 | 2.999 | 2.984 |
| Outer quarter · range | 4 / 4 | 3.776 | 3.760 |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei/Survey) · P2 airfall · 101 sites including four mapped soil pits and the Akechi range

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 101 observations · **0.3115 km³ of bulk fallout** includes 0.2181 km³ inside the 2.38 cm isopach and 0.09343 km³ (30.0%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3056 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3115 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-anei-soil-pits-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-anei-soil-pits-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei) · [Field provenance](../../data/audits/Sakurajima-historical/anei/soil-pits-provenance.json) · [Field audit and sensitivity](../../data/audits/Sakurajima-historical/anei/README.md)

[Phase observations](../../data/inputs/sakurajima-anei-phases.csv) · [101 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 92 complete, 9 partial

The 2 cm outline encloses 96 of 101 sites. The lobe widens northeast across the bay. Near the southern shore the field reaches 229 cm at Arimura (210 cm reported) but overpredicts both Furusato pits by more than a factor of two. Offshore contours bridge unsampled water. Outer-band loss rose as the test set changed. **Limited contour support (extended-perimeter).**

![Sakurajima An-ei eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 96 of 101 accepted records. The largest gap between station bearings spans 104.2° clockwise from 205.5°. It accounts for **0.0166 km³ (5.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 933 cm at the vent. The nearest accepted site is 2.23 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 87 | 1.691 | 92.6% | 5 | 0.579 | 1.168 |
| Quadrants | 87 | 1.726 | 98.5% | 5 | 0.354 | 1.321 |
| Outer distance band | 18 | 2.112 | 83.3% | 3 | 0.442 | 1.731 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 14.71 | 0.3201 | 1.059 | 1.059 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 5.77 and 43.8 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The November 1779 P2 fall is recorded in pumice sections on Sakurajima, archaeological sites in Kyushu, a Kagoshima Bay core and contemporary ashfall accounts across Japan. The 97 observations include 23 added in the second review. A 45 cm soil pit provides a second measured section west of the vent. Only five quantitative accounts beyond Kyushu constrain the northeastern reach. [Field audit and original sources](../../data/audits/Sakurajima-historical/anei/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 97 | 84 | 5 | 1 | 7 |

Five minima enter the fit as point observations at the reported depth. Seven ranges retain both endpoints. A western section with older and younger marker beds supplies one conditional ceiling of 150 cm. The inferred ceiling depends on retention of the deposit in the intervening soil. [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/sakurajima-anei-second-review-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/sakurajima-anei-second-review-fitting.csv) · [Field decisions](../../data/audits/Sakurajima-historical/anei/localities.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/README.md) | **3.46** | 1.45–9.3 | 1.39–229 | 1.790 | 87.3% |

The preceding 97-observation fit integrated to 3.67 km³. The map and pointwise quartile integrals pass their integration checks. The upper end of the conditional 95% volume interval differs by 4.9% between two populations of 16,384 draws. Taking both to 65,536 gives an upper endpoint of 216 km³. The far tail therefore remains highly uncertain even when the numerical checks pass. [Matched model comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/local-direction/README.md#an-ei) · [Preceding 97-site fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4466be6befe44652a3c1661bf16e89b79f32297e/eruptions/sakurajima-anei)

The geographic score and coverage are the original packet metrics and include fitted minima as points. The field-validation table scores the five minima separately as exceedances. Coverage for measured beds alone is 86.4% across the geographic folds. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/report.json) · [Held-out forecasts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/heldout.csv.gz) · [Field validation](../../comparisons/field-validation.csv)

**The distant records matter.** Withholding the farthest quarter removes all five quantitative accounts beyond Kyushu. The direct map then predicts less than 0.0004 cm at each place. Extending the training survey’s final exponential slope puts still less ash there. The [historical evidence check](../../comparisons/distal-tails/ANEI.md) traces the units, accumulation surfaces and influence of the four point depths and one range.

## Isopachs at three scales

![Median P2 fallout in centimetres at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/deposit.png)

The 4 cm outline encloses 88 of 97 fitted sites. The 128 cm inner contour encloses the vent and 10 sites in the same footprint. The observation atlas shows the five distal measurements beyond Kyushu. The field between those accounts and Kyushu lies mainly below the plotted 4 cm level. Circles mark point thicknesses and fitted minima, squares mark ranges and the downward triangle marks the conditional ceiling. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/median-grid.npz) · [Map record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/deposit.json) · [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/support.json.gz)

**Geological review. Defer interpreting the affected feature.** Only a corner of the 32 cm line and parts of the 64 cm loop show around the round 128 cm core, which misses the northeastern 1,000 cm P2-L09 bed. The 32–128 cm loops close near the island, but the 240 cm Ushine report lies between the 16 and 32 cm lines where thinner contours continue east. The 4–8 cm loops stretch east beyond the compact 16–128 cm core, with sparse western support and five distant Japanese records outside the frame. Verify northeast outcrop locations and the Ushine account against local relief and the much thinner neighboring sections.

### Direction and field support

The largest gap between station bearings spans 107.2° clockwise from 202.5°. It accounts for **0.0513 km³ (1.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 45.1 km | 79.5° | 0/75 | 0/2 | 4 | 0 |
| 8 | 24.9 km | 84.0° | 2/67 | 0/1 | 7 | 0 |
| 16 | 15.7 km | 87.0° | 7/40 | — | 12 | 2 |
| 32 | 10 km | 90.0° | 4/27 | — | 10 | 1 |
| 64 | 6.36 km | 93.0° | 4/18 | — | 6 | 2 |
| 128 | 3.86 km | 96.0° | 5/11 | — | 4 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.46 |
| Multi-segment exponential | 0.249 |
| Power law | 1.43 |
| Weibull | 0.359 |

The three fitted laws use 17 shared contour ranks spanning 9.51–152 cm under the survey-majority screen. The power law assigns 1.25 km³ outside its outer anchor on the finite Earth. Its infinite-plane integral diverges. The choice of contour screen has a large effect on the extrapolations. Both screens and their tail diagnostics are archived. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Integration rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the estimated P2 bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The Kurokami observatory excavation exposes about 100 cm of P2. Seven sections in a 1964 grain-size survey preserve 20–300 cm, including local contrasts across rugged lava. The village inquiry gives Sudaki 18–21 cm. Ijichi gives two local depth bands at Kohama, represented once by 90–180 cm. The 45 cm western pit has a tabulated section and a separately registered position. The second western section has a bracketed soil interval. Independent dates or new glass analyses would strengthen the correlations there. [Source and site decisions](../../data/audits/Sakurajima-historical/anei/README.md) · [Western pit map](../../data/sources/sakurajima-historical/anei-review/position-review/README.md)

With both surveys fitted under the same current rule, the 4 cm contour moves from 11.5 to 12.2 km due west and from 37.1 to 41.2 km east-northeast. Omitting three historical minima tied to the same 0.9 cm account extends the east-northeast reach to 58.3 km. Omitting the seven 1964 sections brings it back to 29.5 km. At Kohama the regional median of 52 cm falls below the 90–180 cm local historical range. Eighteen non-fitted sites document the reach of the ash or the limits of local preservation. [Field interpretations and sensitivity table](../../data/audits/Sakurajima-historical/anei/README.md#how-the-interpretations-affect-the-map) · [All 16 refits](../../data/audits/Sakurajima-historical/anei/interpretation-refits.csv) · [Non-fitted site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/sakurajima-anei/results/wrapped-angular-covariance/archive-probes.json) · [Preceding 74-observation case](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8bcef9e98d0277b867ced47ff5a393808e1f64be/eruptions/sakurajima-anei)
