# Taupō eruption

**Eruption age** 232 CE · **Mapped fallout** Rotongaio ash fall, subunit Rn-C. [Dating reference](https://doi.org/10.1177/0959683611425551)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 147 observations · **0.0896 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/taupo-232-smith-rnc-reported.csv) · [Fitting CSV](../../data/inputs/taupo-232-smith-rnc-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/taupo-232/provenance.json)

[Phase observations](../../data/inputs/taupo-232-phases.csv) · [266 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 255 partial, 11 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/taupo-232-expanded-reported.csv) · [Fitting CSV](../../data/inputs/taupo-232-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/taupo-232/PHASES.md)

The Rotongaio C lobes meet at a pronounced waist on the 0.25 cm contour. The western margin crosses unsampled lake water. The field represents one ash bed within phase 4, and four ranges starting at zero supply only upper limits. In the separate Y1–Y5 survey, the 64 cm loop misses 99 of 103 minima at least that thick. The 4 cm lobe reaches 195 km southeast across unsampled water. Only two of seven withheld distal measurements fall within the 95% intervals. The 9.32 km³ integral describes a mixture of incomplete logs. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 89/147 records.**

![Taupō eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 89 of 147 accepted records. The largest gap between station bearings spans 142.3° clockwise from 197.6°. It accounts for **0.0107 km³ (12.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 19.6 cm at the vent. The nearest accepted site is 3.99 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 4 (3) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 137 | 1.259 | 88.9% | 0 | — |
| Quadrants | 137 | 1.890 | 86.4% | 0 | — |
| Outer distance band | 36 | 1.308 | 80.6% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.0896 | 0.03772 | 2.213 | 0.128 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0501 and 0.19 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 147 | 137 | 0 | 4 | 6 |

Smith logged 198 sections. The accepted records describe the Rotongaio C bed of phase 4. Four ranges start at zero and retain only an upper limit. The appendix and original field map provide the site crosswalk.

[Reported CSV](../../data/inputs/taupo-232-smith-rnc-reported.csv) · [Fitting CSV](../../data/inputs/taupo-232-smith-rnc-fitting.csv) · [Field audit](../../data/audits/taupo-232/README.md) · [Sources](../../data/sources/taupo-232/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/README.md) | **0.0841** | 0.0497–0.171 | 0.0525–1.66 | 1.237 | 89.7% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 123 of 137 fall inside their 95% predictive intervals.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Taupō eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 89 of 147 sites (60.5%). The 1 cm display floor prevents 90% coverage. The 8 cm innermost contour encloses the vent and 3 sites in one footprint. Most measured sections lie east or south of the Lake Taupō source. The field west of the lake is extrapolated. Thin and censored sections extend beyond the mapped 1 cm footprint. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/taupo-232/coverage.csv)

**Geological review. Use this feature with caution.** The 2–8 cm loops cross the unsampled lake west of the vent and the 1 cm arc exits north and south of the shore stations. The 2–8 cm loops narrow beside the lake and the northern 1 cm arc leaves the frame west of two 1.5 cm Palmer Mill Road beds. The 1 cm tip bends northwest beyond sampled ground while all three 1.5–2.5 cm Palmer Mill Road beds lie outside 2 cm to its east. Check the northern 1–2 cm turn against the Palmer Mill Road group and plausible vent positions for Rn-C.

### Direction and field support

The largest gap between station bearings spans 142.3° clockwise from 197.6°. It accounts for **0.0113 km³ (13.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.2 km | 349.5° | 12/88 | — | 5 | 0 |
| 2 | 17.3 km | 162.0° | 19/55 | — | 4 | 1 |
| 4 | 11.2 km | 165.0° | 8/14 | — | 1 | 2 |
| 8 | 6.23 km | 165.0° | 0/1 | — | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Taupō eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.0841 |
| Multi-segment exponential | 0.038 |
| Power law | 2.25 |
| Weibull | 0.133 |

The survey-majority screen retains 10 contour ranks. The power law assigns 2.23 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/taupo-232/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The Smithsonian entry carries an uncertain VEI 6 for the entire eruption. Rn-C is an individual ash bed. Smith’s mapped Waiwhiowhio Road label gives 10–20 mm. Its value is tested both as a range and as a ceiling. The other phase 4 subunits and the ignimbrite are outside the target.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 112.9°.

| Survey choice | Sites | Median integral (km³) | Median at RNC-007 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 147 | 0.0841 | 8 | 15 |
| Omit the map reading and four ceilings | 142 | 0.084 | 8 | 15 |
| Use only a 2 cm ceiling at site 165 | 147 | 0.084 | 8.01 | 15 |
| Use the alternative mapped ranges | 147 | 0.0833 | 8.12 | 15 |

[All sensitivity refits](../../data/audits/taupo-232/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/taupo-232/localities.csv) · [Omitted site inventory](../../data/audits/taupo-232/archive-sites.json)
