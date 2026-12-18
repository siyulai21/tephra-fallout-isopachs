# Askja eruption

**Eruption age** 29 March 1875 · **Mapped fallout** Plinian pumice fall, layer D. [Dating reference](https://doi.org/10.1098/rsta.1981.0023)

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
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.299** | 0.255–0.364 | 0.258–0.515 | 1.541 | 83.4% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 112 of 134 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The single held-out minimum has a one-sided negative log score of 3.123. The measured-bed score is 1.536. X1 contributes one interval likelihood.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Askja eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 127 of 136 sites (93.4%). The 256 cm innermost contour encloses the vent and 6 sites in one footprint. The plume crossed eastern Iceland. Distal constraints end at the coast. The origin represents the middle of the mapped vent area on the north side of Öskjuvatn. The standard shoreline omits this small lake. The [survey control overlay](../../data/audits/askja-1875/controls.png) shows the water boundary and vent. Both the register and the vent inherit map registration error. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/askja-1875/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Askja eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.299 |
| Multi-segment exponential | 0.276 |
| Power law | 8.53 |
| Weibull | 1.12 |

The survey-majority screen retains 31 contour ranks. The power law assigns 8.32 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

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
