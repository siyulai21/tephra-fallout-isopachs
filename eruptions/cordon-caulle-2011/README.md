# Cordón Caulle 2011 eruption

**Eruption age** 4–5 June 2011 · **Mapped fallout** Unit I pumice and ash fallout (layers A–F). [Dating reference](https://doi.org/10.1007/s00445-014-0898-3)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 76 | 75 | 1 | 0 | 0 |

The 96 surveyed sections include 75 positive whole-unit thicknesses and a 3 cm minimum from a partial section. Nineteen zeros and one blank total have no quantified local detection threshold. [Reported CSV](../../data/inputs/cordon-caulle-2011-unit-i-reported.csv) · [Fitting CSV](../../data/inputs/cordon-caulle-2011-unit-i-fitting.csv) · [Field audit](../../data/audits/cordon-caulle-2011/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.632** | 0.391–1.17 | 0.355–4.88 | 1.672 | 84.2% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 64 of 75 fall inside their 95% predictive intervals. The 1 reported minimum has a geographic one-sided negative log score of 9.189. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cordón Caulle 2011 eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 59 of 76 sites (77.6%). The 32 cm innermost contour encloses the vent and 2 sites in the same footprint. Seventy of 76 sections lie east or southeast of the source. The 1 cm display floor leaves some sub-centimetre sites outside the outer contour. The upwind outline has little field support. The full-deposit contour view contains 74 sites. The observation atlas locates all 76. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/cordon-caulle-2011/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cordón Caulle 2011 eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.632 |
| Multi-segment exponential | 0.29 |
| Power law | 0.711 |
| Weibull | 0.711 |

The principal survey-majority screen retains 17 contour ranks. The power law assigns 0.49 km³ beyond the outer fitted rank. Its fitted infinite-plane tail is finite. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Pistolesi et al. obtained 0.44–0.88 km³ for A–F using alternative thinning fits and reported a mean of 0.75 km³. Later eruptive units have separate volumes. [Field study](https://doi.org/10.1007/s00445-014-0898-3)

## Sensitivity to field decisions

Removing the 6 mm Ingeniero Jacobacci deposit lowers the median to 0.479 km³. Removing the 86 cm Río Gol Gol section gives 0.584 km³. Removing the two stations with negative subtotals in the original Word table gives 0.642 km³. The survey’s individual UTM zones and the 2011 vent position are essential to the map. [All sensitivity refits](../../data/audits/cordon-caulle-2011/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/cordon-caulle-2011/localities.csv)
