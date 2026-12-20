# Mocho-Choshuenco, Huilo eruption

**Eruption age** 8,422–7,982 cal yr BP · **Mapped fallout** Main pumice fall, MC9A. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 37 | 35 | 0 | 1 | 1 |

The MC9A target is the principal pumice bed. The site audit separates the later scoria and retains the original 5–10 m interval and the <40 cm ceiling. The Liquiñe terrace supplies a 10 cm pumice observation.

[Reported CSV](../../data/inputs/mocho-huilo-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-huilo-field-sections-fitting.csv) · [Field audit](../../data/audits/mocho-huilo/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **2.19** | 1.45–3.55 | 1.13–13 | 0.978 | 94.4% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 33 of 35 fall inside their 95% predictive intervals.

**Do not interpret the posterior mean as the size of this eruption.** Under the [full model](../../comparisons/wrapped-angular-covariance/enco-convex-events/README.md), fields exceeding a million km³ account for over 99% of that mean. The [mean](../../comparisons/wrapped-angular-covariance/enco-huilo/README.md) exceeds 26,121 km³ for the full model and falls below 11.292 km³ for the stored approximation. These extreme extrapolations make the mean unreliable. The table reports the integral of median thickness and a conditional interval from the stored fit. The mean comparison cannot establish the accuracy of either.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Huilo eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 16 cm outer contour encloses 35 of 37 sites (94.6%). The 512 cm innermost contour encloses the vent and 2 sites in one footprint. Section 130106-05 records 13 cm about 6.7 km west. The 40 cm upper limit at 090406-2 lies about 9 km north, just west of the reference meridian. The shared complex reference point approximates the vent. The volume depends on how the fit connects the high flank to more distant eastern and northern sites. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mocho-huilo/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Huilo eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 2.19 |
| Multi-segment exponential | 1.57 |
| Power law | 33.8 |
| Weibull | 1.7 |

The survey-majority screen retains 6 contour ranks. The power law assigns 32.9 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, estimate 2.2 km³. The two thick high-flank sections appear in both field registers. A mixed Carirriñe horizon has conflicting thicknesses and no phase boundary. Counting it as a ceiling assumes the full target is preserved within the mixed host.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 71.7°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-140 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 37 | 2.19 | 717 | 70 |
| Omit the high-flank pair | 35 | 1.84 | 154 | 65 |
| Omit type column E | 36 | 2.24 | 715 | 70 |
| Omit Liquiñe | 36 | 2.23 | 716 | 70 |
| Omit the 40 cm ceiling at 090406-2 | 36 | 2.2 | 725 | 70 |
| Assume a complete 3.1 cm host | 38 | 1.88 | 694 | 55 |

[All sensitivity refits](../../data/audits/mocho-huilo/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mocho-huilo/localities.csv) · [Omitted site inventory](../../data/audits/mocho-huilo/archive-sites.json)
