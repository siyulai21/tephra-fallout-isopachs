# Mocho-Choshuenco, Neltume eruption

**Eruption age** 12,393–10,389 cal yr BP · **Mapped fallout** Main pumice fall, MC4C. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 63 | 57 | 3 | 0 | 3 |

The MC4C audit links 87 workbook entries and 18 additional checks. The Carirriñe core ends within the pumice. Two logs at Palguín constrain one section to 32–39 cm.

[Reported CSV](../../data/inputs/mocho-neltume-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-neltume-field-sections-fitting.csv) · [Field audit](../../data/audits/mocho-neltume/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **3.54** | 2.31–5.75 | 2.09–17.6 | 1.534 | 93.0% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 54 of 57 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The 3 held-out minima have a mean one-sided negative log score of 0.828. The measured-bed score is 1.416.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Neltume eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm outer contour encloses 59 of 63 sites (93.7%). The 256 cm innermost contour encloses the vent and 8 sites in one footprint. Of 63 accepted sites, 33 lie north of the complex and 16 northeast. Coverage drops off sharply to the south. The complex reference point approximates the prehistoric vent. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mocho-neltume/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Neltume eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.54 |
| Multi-segment exponential | 2.85 |
| Power law | 91.4 |
| Weibull | 2.69 |

The survey-majority screen retains 12 contour ranks. The power law assigns 89.4 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, estimate 5.3 km³ for this fall. A distinct 8 m outcrop and three minima provide large thickness contrasts. The fitted core preserves only 1.2 cm or more. The underlying sand with reworked Neltume lenses at Liquiñe cannot constrain the local primary thickness.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 29.9°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-092 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 63 | 3.54 | 273 | 115 |
| Omit the 8 m bed | 62 | 3.46 | 247 | 115 |
| Omit all minima | 60 | 3.42 | 312 | 110 |
| Omit Cu1 and the lake core | 61 | 3.52 | 342 | 110 |
| Omit the Palguín logs | 62 | 3.58 | 266 | 115 |
| Use only the basal 7 cm at SD6-036 | 63 | 3.51 | 270 | 115 |

[All sensitivity refits](../../data/audits/mocho-neltume/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mocho-neltume/localities.csv) · [Omitted site inventory](../../data/audits/mocho-neltume/archive-sites.json)
