# Askja eruption

**Eruption age** 29 March 1875 · **Mapped fallout** Plinian pumice fall, layer D. [Dating reference](https://doi.org/10.1098/rsta.1981.0023)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 136 observations · **0.3654 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/askja-1875-sparks-layer-d-reported.csv) · [Fitting CSV](../../data/inputs/askja-1875-sparks-layer-d-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/askja-1875/provenance.json)

[Phase observations](../../data/inputs/askja-1875-phases.csv) · [208 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 202 partial, 6 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/askja-1875-expanded-reported.csv) · [Fitting CSV](../../data/inputs/askja-1875-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/askja-1875/PHASES.md)

Layer D reaches 2.0–2.1 cm at stations 093 and 101 in eastern Iceland. Nearby readings of 0.5 and 0.6 cm also lie inside the 1 cm contour. The thin contours draw closer together on the western side. The eastern survey ends at the coast, leaving the pointed offshore tip uncertain. The expanded map puts the 2 cm bed at Seyðisfjörður outside its 2 cm contour. Only that pit supplies a measured bed for validation. Half of the expanded volume lies beyond the outermost site. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Askja eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 130 of 136 accepted records. The largest gap between station bearings spans 88.4° clockwise from 139.5°. It accounts for **0.00923 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.14e+03 cm at the vent. The nearest accepted site is 0.91 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 1 (1) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 3 (3) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 134 | 1.440 | 87.7% | 1 | 2.651 |
| Quadrants | 134 | 2.711 | 59.0% | 1 | 1.707 |
| Outer distance band | 34 | 0.974 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3654 | 0.3102 | 9.754 | 5.938 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.29 and 0.493 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 136 | 134 | 1 | 0 | 1 |

Sparks, Wilson and Sigurdsson mapped 136 field stations across three scales. Two dots have ambiguous labels of 35 and 180 cm. Both remain outside the main reconstruction. One exposure preserves more than 216 cm.

Two [later rim sections](../../data/audits/askja-1875/sections/README.md) add a 179–200 cm interval at Carey’s X1 and 290 cm at Meara’s 07-61. Both positions come from maps. X1 and Sparks 011 are closer than the registration uncertainty. The sensitivity runs test possible overlap and alternative positions.

[Reported CSV](../../data/inputs/askja-1875-sparks-layer-d-reported.csv) · [Fitting CSV](../../data/inputs/askja-1875-sparks-layer-d-fitting.csv) · [Field audit](../../data/audits/askja-1875/README.md) · [Sources](../../data/sources/askja-1875/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/README.md) | **0.299** | 0.255–0.364 | 0.258–0.515 | 1.541 | 83.4% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 112 of 134 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The single held-out minimum has a one-sided negative log score of 3.123. The measured-bed score is 1.536. X1 contributes one interval likelihood.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Askja eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 127 of 136 sites (93.4%). The 256 cm innermost contour encloses the vent and 6 sites in one footprint. The plume crossed eastern Iceland. Distal constraints end at the coast. The origin represents the middle of the mapped vent area on the north side of Öskjuvatn. The standard shoreline omits this small lake. The [survey control overlay](../../data/audits/askja-1875/controls.png) shows the water boundary and vent. Both the register and the vent inherit map registration error. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/askja-1875/coverage.csv)

**Geological review. Use this feature with caution.** The cropped 4–128 cm arcs surround a 256 cm loop that misses 440–480 cm eastern beds yet encloses the 179–200 cm X1 interval. The 1–16 cm lines exit east. At 6 km along the plume, the 64 cm line misses two 66–70 cm beds amid crowded 32–256 cm loops. The 1–8 cm loops follow measured thinning to the east coast, while the unlabeled 16–256 cm loops crowd together near the vent. Check eastern rim registration and the 64–256 cm crossings against the mapped vent area and lake margin.

### Direction and field support

The largest gap between station bearings spans 88.4° clockwise from 139.5°. It accounts for **0.00927 km³ (3.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 153 km | 82.5° | 4/122 | 0/1 | 7 | 0 |
| 2 | 118 km | 82.5° | 7/110 | 0/1 | 5 | 0 |
| 4 | 86.4 km | 82.5° | 7/91 | 0/1 | 4 | 0 |
| 8 | 56 km | 82.5° | 13/73 | 0/1 | 6 | 0 |
| 16 | 29.7 km | 82.5° | 7/41 | 0/1 | 7 | 0 |
| 32 | 12.1 km | 84.0° | 5/20 | 0/1 | 5 | 0 |
| 64 | 3.27 km | 88.5° | 4/16 | 0/1 | 1 | 0 |
| 128 | 2.07 km | 91.5° | 1/8 | 0/1 | 1 | 0 |
| 256 | 1.4 km | 93.0° | 3/6 | — | 1 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Askja eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.299 |
| Multi-segment exponential | 0.276 |
| Power law | 8.53 |
| Weibull | 1.12 |

The survey-majority screen retains 31 contour ranks. The power law assigns 8.32 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/askja-1875/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Sparks et al. (1981), Table 2, report 0.567 km³ observed and 0.046 km³ inferred missing, or 0.613 km³ of layer D. That exceeds this median reconstruction. The authors’ 0.782 km³ covers B through E. Compaction, loess, rooting, wind redistribution and local depressions affect the historic sections.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 83.8°.

| Survey choice | Sites | Median integral (km³) | Median at ASK-D-017 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 136 | 0.299 | 209 | 150 |
| Omit both later sections | 134 | 0.2995 | 211 | 150 |
| Omit X1 | 135 | 0.2996 | 212 | 150 |
| Omit 07-61 | 135 | 0.299 | 208 | 150 |
| Omit Sparks 011 and 016 | 134 | 0.2981 | 203 | 150 |
| Use alternative rim positions | 136 | 0.2989 | 207 | 150 |
| Omit the Sparks proximal inset | 113 | 0.2827 | 153 | 150 |
| Assign 180 cm to 009 and 35 cm to 010 | 138 | 0.2951 | 195 | 150 |
| Reverse the two assignments | 138 | 0.2947 | 191 | 150 |
| Use the regional scale bar | 136 | 0.295 | 209 | 150 |

[All sensitivity refits](../../data/audits/askja-1875/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/askja-1875/localities.csv) · [Omitted site inventory](../../data/audits/askja-1875/archive-sites.json)
