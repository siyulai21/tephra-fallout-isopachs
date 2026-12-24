# El Chichón eruption

**Eruption age** 4 April 1982 · 01:35 UTC · **Mapped fallout** Plinian airfall, unit B. [Dating reference](https://doi.org/10.1007/BF01046547)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 63 observations · **0.2815 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/el-chichon-1982-carey-1986-reported.csv) · [Fitting CSV](../../data/inputs/el-chichon-1982-carey-1986-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/el-chichon-1982/provenance.json)

[Phase observations](../../data/inputs/el-chichon-1982-phases.csv) · [123 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 116 partial, 7 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/el-chichon-1982-expanded-reported.csv) · [Fitting CSV](../../data/inputs/el-chichon-1982-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/el-chichon-1982/PHASES.md)

The eastern survey constrains Unit B better than the southwestern flank. An isolated 0.6 cm bed west-southwest of the vent gives little control on the intervening 1 cm contour. Six reported zeros lack detection limits. The expanded survey puts Ostuacán outside the 2 cm contour despite a reported 15–20 cm range. The Pozo Petrolero marsh core is its only measured bed for validation. About 37% of the expanded volume lies beyond the farthest site. **The 1 cm line encloses only 47/63 records.**

![El Chichón eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 47 of 63 accepted records. The largest gap between station bearings spans 48.7° clockwise from 292.1°. It accounts for **0.00337 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 8.36 cm 0.969 km from the vent at 126.0° clockwise from north. The nearest accepted site is 2.35 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 63 | 1.130 | 95.2% | 0 | — |
| Quadrants | 63 | 2.034 | 78.1% | 0 | — |
| Outer distance band | 16 | 1.134 | 93.8% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2815 | 0.1574 | 127.8 | 0.1337 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.144 and 0.656 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 63 | 63 | 0 | 0 | 0 |

The survey has 69 B-fall stations, including six zero entries without a quantified recognition threshold. The 63 positive readings are distinct. [Carey and Sigurdsson (1986)](https://doi.org/10.1007/BF01046547) give the B-phase timing in UTC.

[Reported CSV](../../data/inputs/el-chichon-1982-carey-1986-reported.csv) · [Fitting CSV](../../data/inputs/el-chichon-1982-carey-1986-fitting.csv) · [Field audit](../../data/audits/el-chichon-1982/README.md) · [Sources](../../data/sources/el-chichon-1982/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/README.md) | **0.274** | 0.151–0.608 | 0.148–9.5 | 1.087 | 96.9% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 61 of 63 fall inside their 95% predictive intervals.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of El Chichón eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 47 of 63 sites (74.6%). The 1 cm display floor prevents 90% coverage. The 4 cm innermost contour encloses the vent and 14 sites in one footprint. Thirteen sites lie within 6 km of the vent. ECB-074 supplies an isolated west-southwest measurement. The northwestern sector is unsampled. The field east of the volcano is better constrained. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/el-chichon-1982/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The cropped 1–4 cm arcs track thinner beds north of the vent, but the 4 cm line leaves a 7 cm southwestern bed outside. The 4 cm loop encloses a 1.5 cm bed east of the vent, while the clipped 1–2 cm arcs cross sparsely sampled southwestern terrain. Eastern stations support the 2–4 cm loops, but the 1 cm line reaches 57 km south-southwest, 42 km from the nearest fitted site. Compare the 1 cm reach near 212° with and without ECB-074. The earlier sensitivity followed 244.2°.

### Direction and field support

The largest gap between station bearings spans 48.7° clockwise from 292.1°. It accounts for **0.00249 km³ (0.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56.9 km | 211.5° | 3/49 | — | 1 | 0 |
| 2 | 31.6 km | 97.5° | 7/34 | — | 4 | 0 |
| 4 | 12.8 km | 114.0° | 5/16 | — | 3 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for El Chichón eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.274 |
| Multi-segment exponential | 0.163 |
| Power law | 130 |
| Weibull | 0.138 |

The survey-majority screen retains 10 contour ranks. The power law assigns 130 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/el-chichon-1982/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The VEI 5 rating covers the 1982 eruption. The model isolates the B fall and excludes A and C, surges and other currents. Aggregate town and soil totals cannot be allocated to B without local stratigraphy. Published aggregate volumes encompass additional deposits.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 244.2°.

| Survey choice | Sites | Median integral (km³) | Median at ECB-049 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 63 | 0.274 | 5.52 | 15 |
| Omit the isolated western site | 62 | 0.129 | 6.07 | 5 |
| Omit ECB-048 | 62 | 0.273 | 5.48 | 15 |
| Use the projected position for ECB-048 | 63 | 0.274 | 5.5 | 15 |
| Omit the 14 and 20 cm proximal readings | 61 | 0.307 | 4.09 | 25 |

[All sensitivity refits](../../data/audits/el-chichon-1982/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/el-chichon-1982/localities.csv) · [Omitted site inventory](../../data/audits/el-chichon-1982/archive-sites.json)
