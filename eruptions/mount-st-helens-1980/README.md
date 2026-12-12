# Mount St. Helens eruption

**Eruption age** 18 May 1980 · **Mapped fallout** Blast-cloud, sustained column and co-ignimbrite fallout. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=321050&vtab=Eruptions)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 180 | 180 | 0 | 0 | 0 |

The May 18 survey contains 235 separate locations. The accepted series includes 33 Montana records, mostly thickness equivalents inferred from loading. The audit retains the conversion, dates and later preservation evidence.

[Reported CSV](../../data/inputs/mount-st-helens-1980-durant-2009-reported.csv) · [Fitting CSV](../../data/inputs/mount-st-helens-1980-durant-2009-fitting.csv) · [Field audit](../../data/audits/mount-st-helens-1980/README.md) · [Sources](../../data/sources/mount-st-helens-1980/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **3.8** | 2.15–6.87 | 1.21–21 | 2.213 | 80.6% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 145 of 180 fall inside their 95% predictive intervals.

[Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mount St. Helens eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 67 of 180 sites (37.2%). The 1 cm display floor prevents 90% coverage. The 32 cm innermost contour encloses the vent and 1 site in one footprint. The overview is framed on the deposit contours. The observation atlas shows the much longer distal transect. The western edge is especially sensitive to the reports at Morton and Mossyrock. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mount-st-helens-1980/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mount St. Helens eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.8 |
| Multi-segment exponential | 3.68 |
| Power law | 6.54 |
| Weibull | 3.76 |

The survey-majority screen retains 28 contour ranks. The power law assigns 3.04 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The target includes fallout from the blast cloud, sustained column and co-ignimbrite plumes. It excludes ground-hugging deposits and later eruptions. The western reports and possible changes before the June survey make this volume highly sensitive to site selection. The conditional interval does not include that uncertainty.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 88.3°.

| Survey choice | Sites | Median integral (km³) | Median at MSH-CAREY1 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 180 | 3.82 | 38.4 | 40 |
| Omit Morton and Mossyrock | 178 | 1.29 | 22.6 | 35 |
| Omit the Montana traverse | 147 | 3.75 | 38.4 | 40 |
| Omit JD1 and JD21 | 178 | 2.24 | 28.9 | 30 |
| Omit the June ASW transect | 155 | 2.66 | 30 | 35 |

[All sensitivity refits](../../data/audits/mount-st-helens-1980/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mount-st-helens-1980/localities.csv) · [Omitted site inventory](../../data/audits/mount-st-helens-1980/archive-sites.json)
