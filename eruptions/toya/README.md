# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Tōya co-ignimbrite ash fallout. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 57 | 43 | 3 | 5 | 6 |

The 62 GSJ ash localities are reconciled with original sections and core logs. The field guide adds one independently located 5 cm bed. Dispersed ash, trace occurrences and mixed proximal deposits have separate field decisions. [Reported CSV](../../data/inputs/toya-field-review-reported.csv) · [Fitting CSV](../../data/inputs/toya-field-review-fitting.csv) · [Field audit](../../data/audits/toya/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **48** | 35.6–67.2 | 36.1–100 | 1.100 | 98.1% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 42 of 43 fall inside their 95% predictive intervals. The 3 reported minima have a geographic one-sided negative log score of 0.448 on average. [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Tōya caldera-forming eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 4 cm outer contour encloses 52 of 57 sites (91.2%). The 32 cm innermost contour encloses the vent and 2 sites in the same footprint. The southern sector has 31 of the 57 sites. The oceanic arms and the near-source field between scattered exposures extrapolate beyond the measured sections. The registered origin is the midpoint of the mapped caldera rim’s bounding box. The full-deposit contour view contains 56 sites. The observation atlas locates all 57. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/toya/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Tōya caldera-forming eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 48 |
| Multi-segment exponential | 42.7 |
| Power law | 646 |
| Weibull | 38.6 |

The principal survey-majority screen retains 7 contour ranks. The power law assigns 622 km³ beyond the outer fitted rank. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

GSJ’s independently drawn isopachs give 67–85 km³ of bulk Tōya ash, equivalent in that study to 27–34 km³ dense rock. Its larger total for the caldera-forming eruption also includes the ignimbrite. [GSJ explanatory booklet](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

## Sensitivity to field decisions

The GSJ ceiling of 10 cm at Takushin conflicts with the 100 cm printed in the original field table. Omitting it gives 50.8 km³. Substituting 100 cm gives 58.2 km³. Omitting the three dispersed-ash ceilings gives 53.5 km³. These differences are material alongside the conditional uncertainty for the selected observations. [All sensitivity refits](../../data/audits/toya/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/toya/localities.csv)
