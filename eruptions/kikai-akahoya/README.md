# Kikai–Akahoya eruption

**Eruption age** 7.3 ka · **Mapped fallout** Plinian fallout, Unit A. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2026.108541)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 187 | 159 | 18 | 0 | 10 |

The survey reconciles 766 records across eleven data sheets. The nine component sheets supply 397 entries, including 38 nested tk8 readings. The other two supply 227 totals and 142 survey checks. The [component inventory](../../comparisons/phase-fields/sources/kikai.csv) groups fitted outcrops by the sheets that record them. The Miyawaki excavation is separate. Local minima preserve incomplete sums. Of 186 fitted outcrops in the survey, 110 have component entries only for A4b and nine have no component entry. Missing entries do not establish absence.

[Reported CSV](../../data/inputs/kikai-akahoya-unit-a-reported.csv) · [Fitting CSV](../../data/inputs/kikai-akahoya-unit-a-fitting.csv) · [Field audit](../../data/audits/kikai-akahoya/README.md) · [Sources](../../data/sources/kikai-akahoya/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **4.28** | 3.05–6.24 | 2.62–12.2 | 1.113 | 85.6% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 139 of 159 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The 18 held-out minima have a mean one-sided negative log score of 0.990. The measured-bed score is 0.847.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Kikai–Akahoya eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 2 cm outer contour encloses 179 of 187 sites (95.7%). The 128 cm innermost contour encloses the vent and 20 sites in one footprint. Most constraints are northeast of the caldera. The Smithsonian reference point near Satsuma Iwojima approximates a source in the western caldera. The exact vent is uncertain. The marine and southern sectors have little direct coverage. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/kikai-akahoya/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Kikai–Akahoya eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 4.28 |
| Multi-segment exponential | 3.8 |
| Power law | 229 |
| Weibull | 3.46 |

The survey-majority screen retains 19 contour ranks. The power law assigns 226 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The target is the opening Plinian A sequence. It excludes Unit B currents, later Akahoya ash, tsunami deposits and reworked material. Ten intervals allow for uncertain emplacement of A2 and, at some sites, discrepancies between measured totals and component sums. At [Komoriko](../../data/audits/kikai-akahoya/README.md#which-beds-enter) the 94.5–134.5 cm interval accounts for 5 cm of A2 and a further 35 cm missing from the component sheets. The resulting bulk volume describes a portion of the VEI 7 event.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 43.8°.

| Survey choice | Sites | Median integral (km³) | Median at KA-2023020516 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 187 | 4.28 | 223 | 115 |
| Omit all A2 mixtures | 177 | 4.35 | 240 | 115 |
| Omit the three Iwojima minima | 184 | 4.73 | 56.1 | 115 |
| Omit three incomplete sections | 184 | 4.91 | 236 | 115 |
| Use only individual preserved components | 187 | 4.27 | 221 | 115 |

[All sensitivity refits](../../data/audits/kikai-akahoya/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/kikai-akahoya/localities.csv) · [Omitted site inventory](../../data/audits/kikai-akahoya/archive-sites.json)
