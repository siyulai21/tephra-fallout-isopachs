# Somma–Vesuvius, Pollena eruption

**Eruption age** 5 November 472 CE · **Mapped fallout** Main fallout sequence and late ash. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=211020&vtab=Eruptions)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 123 | 37 | 86 | 0 | 0 |

Di Vito et al. list 573 localities. The complete fall combines the main sequence and late primary ash. At 86 sites only a preserved portion is quantified. The spreadsheet lacks thickness units. The metre interpretation is checked against section descriptions in the audit.

[Reported CSV](../../data/inputs/vesuvius-pollena-472-di-vito-2024-reported.csv) · [Fitting CSV](../../data/inputs/vesuvius-pollena-472-di-vito-2024-fitting.csv) · [Field audit](../../data/audits/vesuvius-pollena-472/README.md) · [Sources](../../data/sources/vesuvius-pollena-472/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.817** | 0.497–1.51 | 0.511–10.8 | 1.420 | 87.7% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 37 of 37 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The 86 held-out minima have a mean one-sided negative log score of 1.642. The measured-bed score is 0.616.

**Use caution with the far upper tail.** No archived draw exceeded one million km³. Yet on the finer integration grid the retained model assigns at least 1.97 in a million probability to volumes larger than Earth. The [independent tail calculation](../../comparisons/wrapped-angular-covariance/enco-tail/README.md#how-far-does-the-problem-extend) shows why the draw checks alone cannot establish physical plausibility. It supplies no corrected estimate of the total.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Somma–Vesuvius, Pollena eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 4 cm outer contour encloses 111 of 123 sites (90.2%). The 128 cm innermost contour encloses the vent and 1 site in one footprint. The northeast sector contains 83 observations. The sparse distal footprint depends on Ariano Irpino. Contours south and west of the deposit extrapolate beyond the surveyed fan. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/vesuvius-pollena-472/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Somma–Vesuvius, Pollena eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.817 |
| Multi-segment exponential | 0.467 |
| Power law | 38.6 |
| Weibull | 1.4 |

The survey-majority screen retains 6 contour ranks. The power law assigns 38.4 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The Smithsonian Global Volcanism Program lists VEI 5. Giudicepietro et al. (2025) give VEI 4. The [field audit](../../data/audits/vesuvius-pollena-472/README.md) documents both interpretations. The fit includes the two primary fallout components and excludes lahars and currents.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 61.9°.

| Survey choice | Sites | Median integral (km³) | Median at DV472-028 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 123 | 0.817 | 11.9 | 90 |
| Retain only whole-bed measurements | 37 | 0.972 | 4.69 | 100 |
| Omit Ariano Irpino | 122 | 0.492 | 12.2 | 55 |
| Use only its 5 cm main-fall minimum | 123 | 0.577 | 12.1 | 65 |
| Omit three thick ash minima | 120 | 0.985 | 12 | 90 |

[All sensitivity refits](../../data/audits/vesuvius-pollena-472/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/vesuvius-pollena-472/localities.csv) · [Omitted site inventory](../../data/audits/vesuvius-pollena-472/archive-sites.json)
