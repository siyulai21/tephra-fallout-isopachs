# Mocho-Choshuenco, Enco eruption

**Eruption age** 1,695–1,465 cal yr BP · **Mapped fallout** Sub-Plinian scoria fall, MC15C. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 42 | 41 | 1 | 0 | 0 |

The VEI 5 rating applies to the Enco sequence. This reconstruction isolates MC15C scoria fall. The audit distinguishes later valley fills, erosive contacts, bomb sizes and chemically identified samples.

[Reported CSV](../../data/inputs/mocho-enco-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-enco-field-sections-fitting.csv) · [Field audit](../../data/audits/mocho-enco/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **1.07** | 0.539–2.53 | 0.524–3,095 | 1.366 | 90.0% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 38 of 41 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The single held-out minimum has a one-sided negative log score of 6.856. The measured-bed score is 1.255.

**The conditional volume interval failed the stability checks. Treat its endpoints as unreliable.** The upper endpoint moved 26.2% on the final draw refinement (limit 12%). The largest difference between integration rules was 1.84% (limit 1%). The separate pointwise map integrals passed their checks.

**The uncertainty model also has a physical failure.** Of 131,072 archived fields, 431 integrate to more than Earth's volume. An independent calculation shows that a small fraction of transport shapes can fit nearby beds and grow enormously beyond the survey. Increasing the draw count alone leaves this problem in place. The [volume-tail audit](../../comparisons/wrapped-angular-covariance/enco-tail/README.md) distinguishes that behavior from numerical error and compares two experimental alternatives. This page retains the original estimates for reproducibility.

**The model admits physically impossible distal fallout.** Of the 131,072 final coherent draws, 431 exceed even the volume of a sphere with Earth’s surface area. This diagnoses the extrapolation prior. Such draws cannot represent volcanic deposits. The median map also places most volume outside the [survey hull](../../comparisons/survey-extent.md). See the [archived draws](results/wrapped-angular-covariance/earth-integrals.json) and [transport comparison plan](../../comparisons/wrapped-angular-covariance/transport-normalization/design.md).

[Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Enco eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm outer contour encloses 40 of 42 sites (95.2%). The 64 cm innermost contour encloses the vent and 5 sites in one footprint. Twenty-eight of 42 sections lie northeast of the complex reference point. The western sector lacks fitted stations. The exact source within the complex and the thickness removed by currents are uncertain. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mocho-enco/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Enco eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 1.07 |
| Multi-segment exponential | 0.876 |
| Power law | 11.1 |
| Weibull | 0.846 |

The site-brackets-only screen retains 12 contour ranks. The power law assigns 10.4 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, separate 0.7 km³ of fall and 1.0 km³ of current deposits. The latter cannot be counted toward the mapped fall. The 19.5 cm total at Carirriñe does not isolate MC15C. The test that uses this total assumes complete local preservation of the target.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 113.1°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-215 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 42 | 1.07 | 81.9 | 65 |
| Omit the position disputed by a photo | 41 | 1.02 | 81 | 70 |
| Omit the 2.1 m maximum | 41 | 1.11 | 77.5 | 70 |
| Remove rows flagged as lacking chemistry | 9 | 0.913 | 159 | 65 |
| Assume a complete 19.5 cm host | 43 | 1.06 | 82.1 | 65 |

[All sensitivity refits](../../data/audits/mocho-enco/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mocho-enco/localities.csv) · [Omitted site inventory](../../data/audits/mocho-enco/archive-sites.json)
