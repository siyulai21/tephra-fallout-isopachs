# Cerro Hudson eruption

**Eruption age** 12–15 August 1991 · **Mapped fallout** Phase II Plinian fallout to the southeast. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Eruptions)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 122 | 122 | 0 | 0 | 0 |

The phase II reconstruction combines measured sections, lake cores, mapped field readings and local reports. The audit checks the older sections against later surveys and keeps the earlier 8 August pulse separate.

The [Argentine review](../../data/audits/hudson-1991/argentina/README.md) adds the 8 cm section at Los Antiguos using a settlement coordinate. Three coherent beds farther east share a reported 2.2–6 cm preserved range. The individual readings and original surface conditions remain unresolved. The coastal 1–2 cm report still has no station assignment.

[Reported CSV](../../data/inputs/hudson-1991-phase-ii-reported.csv) · [Fitting CSV](../../data/inputs/hudson-1991-phase-ii-fitting.csv) · [Field audit](../../data/audits/hudson-1991/README.md) · [Sources](../../data/sources/hudson-1991/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **3.79** | 1.77–10.1 | 1.71–184 | 0.852 | 86.8% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 106 of 122 fall inside their 95% predictive intervals.

[Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cerro Hudson eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 4 cm outer contour encloses 113 of 122 sites (92.6%). The 32 cm innermost contour encloses the vent and 7 sites in one footprint. The 122 sites span 35.8–153.8 km at bearings of 111–169°. Two small clusters contain 96 sites. Neither the ice-covered inner 35 km nor the reported secondary maximum around 500 km in Argentina has a fitted measurement. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/hudson-1991/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cerro Hudson eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.79 |
| Multi-segment exponential | 3.33 |
| Power law | 4.21 |
| Weibull | 3.81 |

The site-brackets-only screen retains 17 contour ranks. The power law assigns 1.20 km³ beyond the outer fitted rank. Its infinite-plane tail is finite. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Lake focusing, compaction, landscape redistribution and the dates of the different surveys can all affect retained thickness. The broad distal and upwind field relies heavily on extrapolation. A whole-quadrant holdout would leave the training set empty. Removing the seven mapped readings increases the estimated volume. Removing the Naranjo town reports moves it in the opposite direction. A tight group of repeated sections provides local information and little independent evidence about other sectors.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 168.6°.

| Survey choice | Sites | Median integral (km³) | Median at H91-K27 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 122 | 3.796 | 32.1 | 100 |
| Omit Los Antiguos | 121 | 3.678 | 31.9 | 100 |
| Use the 20 cm village estimate | 122 | 3.809 | 31.1 | 95 |
| Exclude lake cores | 89 | 2.968 | 31.1 | 100 |
| Exclude the 2020 survey | 26 | 5.086 | 33.4 | 110 |
| Omit the seven Banks and Iven sites | 115 | 6.268 | 31.8 | 100 |
| Use the alternative map registration | 122 | 3.819 | 32.2 | 100 |
| Omit Naranjo town reports | 113 | 1.479 | 25.5 | 40 |
| Omit the Kratzmann sections | 114 | 6.915 | 4.1 | 110 |

[All sensitivity refits](../../data/audits/hudson-1991/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/hudson-1991/localities.csv) · [Omitted site inventory](../../data/audits/hudson-1991/archive-sites.json)
