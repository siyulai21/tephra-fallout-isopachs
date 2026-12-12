# Cerro Hudson eruption

**Eruption age** 12–15 August 1991 · **Mapped fallout** Phase II Plinian fallout to the southeast. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Eruptions)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 121 | 121 | 0 | 0 | 0 |

The phase II reconstruction combines measured sections, lake cores, mapped field readings and local reports. The audit checks the older sections against later surveys and keeps the earlier 8 August pulse separate.

[Reported CSV](../../data/inputs/hudson-1991-phase-ii-reported.csv) · [Fitting CSV](../../data/inputs/hudson-1991-phase-ii-fitting.csv) · [Field audit](../../data/audits/hudson-1991/README.md) · [Sources](../../data/sources/hudson-1991/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **3.68** | 1.74–9.71 | 1.67–177 | 0.892 | 87.6% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 106 of 121 fall inside their 95% predictive intervals.

[Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cerro Hudson eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 2 cm outer contour encloses 117 of 121 sites (96.7%). The 32 cm innermost contour encloses the vent and 6 sites in one footprint. The 121 sites span 35.8–153.8 km at bearings of 111–169°. Two small clusters contain 96 sites. Neither the ice-covered inner 35 km nor the reported secondary maximum around 500 km in Argentina has a fitted measurement. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/hudson-1991/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cerro Hudson eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.68 |
| Multi-segment exponential | 3.27 |
| Power law | 4.04 |
| Weibull | 3.71 |

The site-brackets-only screen retains 18 contour ranks. The power law assigns 1.07 km³ beyond the outer fitted rank. Its infinite-plane tail is finite. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Lake focusing, compaction, landscape redistribution and the dates of the different surveys can all affect retained thickness. The broad distal and upwind field relies heavily on extrapolation. A whole-quadrant holdout would leave the training set empty. Removing the seven mapped readings doubles the estimated volume. Removing the town reports moves it in the opposite direction. A tight group of repeated sections provides local information and little independent evidence about other sectors.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 168.6°.

| Survey choice | Sites | Median integral (km³) | Median at H91-K27 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 121 | 3.68 | 31.9 | 100 |
| Exclude lake cores | 88 | 2.91 | 31.3 | 100 |
| Exclude the 2020 survey | 25 | 5.12 | 33.6 | 110 |
| Omit the seven Banks and Iven sites | 114 | 7.47 | 33.7 | 100 |
| Use the alternative map registration | 121 | 3.69 | 32 | 100 |
| Omit town reports | 112 | 1.41 | 25.7 | 40 |
| Omit the section series | 113 | 5.66 | 4.34 | 105 |

[All sensitivity refits](../../data/audits/hudson-1991/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/hudson-1991/localities.csv) · [Omitted site inventory](../../data/audits/hudson-1991/archive-sites.json)
