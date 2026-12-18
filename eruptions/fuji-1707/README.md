# Mount Fuji Hōei eruption

**Eruption age** 16 December 1707 · **Mapped fallout** Opening Plinian fall, Unit A. [Dating reference](https://doi.org/10.1007/s00445-015-0967-2)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 69 | 69 | 0 | 0 | 0 |

Miyaji et al. provide 96 locations in a multilayer survey. The thickness audit checks 1,536 map labels. Only the first pale pumice fall is mapped. The field record at Tokyo-Hongo supports 0.2 cm after unit conversion.

[Reported CSV](../../data/inputs/fuji-1707-unit-a-reported.csv) · [Fitting CSV](../../data/inputs/fuji-1707-unit-a-fitting.csv) · [Field audit](../../data/audits/fuji-1707/README.md) · [Sources](../../data/sources/fuji-1707/README.md) · [Observation atlas and site index](observations/README.md)

**Source correction awaiting republication.** At Fuji Speedway (SPEED, HO-A-028), [Miyaji et al. (2011), Table 2, p. 232](../../data/audits/fuji-hoei-revision/nihon-review/README.md) give **3.5 cm** for Unit A. The released fit uses the rounded 4 cm map label. In the [one-site sensitivity test](#sensitivity-to-field-decisions) the median integral changes from 0.24388 to 0.24420 km³.

Two larger uncertainties remain. The two thickest readings, 60 cm at MK-4 and 50 cm at MK-2, may belong to [later Ho-Ib](../../data/audits/fuji-hoei-revision/opening-candidate/README.md). In [development fits](../../data/audits/fuji-hoei-revision/opening-profiles/README.md#the-same-93-stations-at-five-origins), moving the assumed vent 818 m with the same 69 sites raised the median integral from 0.244 to 0.545 km³. Almost all of the increase lay inside the nearest site. With 93 sites the change reversed direction.

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.243** | 0.159–0.399 | 0.13–1.16 | 1.266 | 89.8% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 62 of 69 fall inside their 95% predictive intervals.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mount Fuji Hōei eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 66 of 69 sites (95.7%). The 64 cm innermost contour encloses the vent and 1 site in one footprint. All accepted sites lie east of the source. Most are clustered along the eastern flank and the distal footprint depends on a small number of sections. Westward continuation is unconstrained. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/fuji-1707/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mount Fuji Hōei eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.243 |
| Multi-segment exponential | 0.155 |
| Power law | 2.32 |
| Weibull | 0.228 |

The survey-majority screen retains 14 contour ranks. The power law assigns 2.19 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Unit A is the basal part of Ho-I. Magill et al. (2015), Table 4, give 5.0–8.5 × 10¹⁰ kg for this unit, equivalent to 0.050–0.085 km³ at their assumed 1,000 kg/m³. This reconstruction is larger. Its geographic coverage and extrapolation contribute uncertainty beyond the conditional interval.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 81.7°.

| Survey choice | Sites | Median integral (km³) | Median at HO-A-040 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 69 | 0.244 | 94.2 | 80 |
| Omit Tokyo-Hongo | 68 | 0.201 | 97.6 | 70 |
| Omit Ichihara | 68 | 0.258 | 94.3 | 85 |
| Omit the thickest exposure | 68 | 0.287 | 118 | 80 |
| Use the tabulated 3.5 cm at SPEED | 69 | 0.244 | 94.3 | 80 |

[All sensitivity refits](../../data/audits/fuji-1707/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/fuji-1707/localities.csv) · [Omitted site inventory](../../data/audits/fuji-1707/archive-sites.json)
