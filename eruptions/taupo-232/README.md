# Taupō eruption

**Eruption age** 232 CE · **Mapped fallout** Rotongaio ash fall, subunit Rn-C. [Dating reference](https://doi.org/10.1177/0959683611425551)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 147 | 137 | 0 | 4 | 6 |

Smith logged 198 sections. The accepted records describe the Rotongaio C bed of phase 4. Four ranges start at zero and retain only an upper limit. The appendix and original field map provide the site crosswalk.

[Reported CSV](../../data/inputs/taupo-232-smith-rnc-reported.csv) · [Fitting CSV](../../data/inputs/taupo-232-smith-rnc-fitting.csv) · [Field audit](../../data/audits/taupo-232/README.md) · [Sources](../../data/sources/taupo-232/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.0841** | 0.0497–0.171 | 0.0525–1.66 | 1.237 | 89.7% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 123 of 137 fall inside their 95% predictive intervals.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Taupō eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 89 of 147 sites (60.5%). The 1 cm display floor prevents 90% coverage. The 8 cm innermost contour encloses the vent and 3 sites in one footprint. Most measured sections lie east or south of the Lake Taupō source. The field west of the lake is extrapolated. Thin and censored sections extend beyond the mapped 1 cm footprint. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/taupo-232/coverage.csv)

**Geological review. Use this feature with caution.** The 2–8 cm loops cross the unsampled lake west of the vent and the 1 cm arc exits north and south of the shore stations. The 2–8 cm loops narrow beside the lake and the northern 1 cm arc leaves the frame west of two 1.5 cm Palmer Mill Road beds. The 1 cm tip bends northwest beyond sampled ground while all three 1.5–2.5 cm Palmer Mill Road beds lie outside 2 cm to its east. Check the northern 1–2 cm turn against the Palmer Mill Road group and plausible vent positions for Rn-C.

### Direction and field support

The largest gap between station bearings spans 142.3° clockwise from 197.6°. It accounts for **0.0113 km³ (13.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.2 km | 349.5° | 12/88 | — | 5 | 0 |
| 2 | 17.3 km | 162.0° | 19/55 | — | 4 | 1 |
| 4 | 11.2 km | 165.0° | 8/14 | — | 1 | 2 |
| 8 | 6.23 km | 165.0° | 0/1 | — | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Taupō eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.0841 |
| Multi-segment exponential | 0.038 |
| Power law | 2.25 |
| Weibull | 0.133 |

The survey-majority screen retains 10 contour ranks. The power law assigns 2.23 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The Smithsonian entry carries an uncertain VEI 6 for the entire eruption. Rn-C is an individual ash bed. Smith’s mapped Waiwhiowhio Road label gives 10–20 mm. Its value is tested both as a range and as a ceiling. The other phase 4 subunits and the ignimbrite are outside the target.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 112.9°.

| Survey choice | Sites | Median integral (km³) | Median at RNC-007 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 147 | 0.0841 | 8 | 15 |
| Omit the map reading and four ceilings | 142 | 0.084 | 8 | 15 |
| Use only a 2 cm ceiling at site 165 | 147 | 0.084 | 8.01 | 15 |
| Use the alternative mapped ranges | 147 | 0.0833 | 8.12 | 15 |

[All sensitivity refits](../../data/audits/taupo-232/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/taupo-232/localities.csv) · [Omitted site inventory](../../data/audits/taupo-232/archive-sites.json)
