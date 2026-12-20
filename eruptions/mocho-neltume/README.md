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

**Geological review. Use this feature with caution.** The 128–256 cm contours extend north through thick pumice, while the 8–64 cm arcs wrap south past only two southern measurements. The 128–256 cm loops close northward, but the clipped 8–64 cm fan excludes the eastern 14 cm bed and 12–15 cm Cu1-5 interval. The 32–256 cm contours follow the northern survey. The 16 and 8 cm tips reach 88 and 112 km north of the vent, past the last sites at 64 km. Check the northern taper beyond the 63 cm outcrop and test the eastern edge against Cu1-5 and CLD163.

### Direction and field support

The largest gap between station bearings spans 128.9° clockwise from 132.7°. It accounts for **0.0839 km³ (2.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 113 km | 10.5° | 2/55 | 0/2 | 2 | 1 |
| 16 | 89.5 km | 10.5° | 2/46 | 0/2 | 4 | 0 |
| 32 | 69.3 km | 10.5° | 0/39 | 0/2 | 8 | 0 |
| 64 | 52.1 km | 9.0° | 3/32 | 0/2 | 2 | 0 |
| 128 | 36.8 km | 9.0° | 7/19 | 1/2 | 1 | 0 |
| 256 | 22.1 km | 7.5° | 3/8 | 0/1 | 1 | 0 |

<!-- end of generated contour table -->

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
