# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Tōya co-ignimbrite ash fallout. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 60 | 45 | 3 | 6 | 6 |

The 62 GSJ ash localities are reconciled with original sections and core logs. The field guide adds a 5 cm bed. Three additional boreholes contribute 1.5 cm at GH99-1246, about 1 cm at BT1, and a conditional ≤65 cm at NGA-1. At C9001C the 6.5 cm continuous bed replaces the 12 cm compiled value. Dispersed ash, trace occurrences and mixed proximal deposits have separate field decisions. [Reported CSV](../../data/inputs/toya-field-review-reported.csv) · [Fitting CSV](../../data/inputs/toya-field-review-fitting.csv) · [Field audit](../../data/audits/toya/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **41.1** | 27.5–63 | 22.4–121 | 1.318 | 94.1% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 42 of 45 fall inside their 95% predictive intervals. The 3 reported minima have a geographic one-sided negative log score of 0.422 on average. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Tōya caldera-forming eruption at three scales](results/wrapped-angular-covariance/deposit.png)

The 2 cm outer contour encloses 59 of 60 sites (98.3%). The 16 cm innermost contour encloses the vent and 23 sites in one footprint. The southern sector contains 31 of the 60 sites. The oceanic arms and the near-source field between scattered exposures extrapolate beyond the measured sections. The source is the midpoint of the mapped caldera rim’s bounding box. The full-deposit view contains all 60 sites. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/toya/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Tōya caldera-forming eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 41.1 |
| Multi-segment exponential | 36.6 |
| Power law | 392 |
| Weibull | 33.6 |

The principal survey-majority screen retains 10 contour ranks. The power law assigns 368 km³ beyond the outer fitted rank. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

GSJ’s independently drawn isopachs give 67–85 km³ of bulk Tōya ash, equivalent in that study to 27–34 km³ dense rock. Its larger total for the caldera-forming eruption also includes the ignimbrite. [GSJ explanatory booklet](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

## Sensitivity to field decisions

The GSJ ceiling of 10 cm at Takushin conflicts with the 100 cm printed in the original field table. Omitting it gives 43.1 km³. Substituting 100 cm gives 51.9 km³. Omitting the three dispersed-ash ceilings gives 46.9 km³. These differences are material alongside the conditional uncertainty for the selected observations. [All sensitivity refits](../../data/audits/toya/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/toya/localities.csv)

Before admission, the regional field at Tomakomai BT1 had a median of 32.6 cm. Including the roughly 1 cm bed brings the fitted median to 21.8 cm. Karumai and Ninomiya still each record 30 cm within 13 km. At Naganuma the fitted 21.2 cm satisfies the conditional 65 cm ceiling. The offshore GH99-1246 assignment remains provisional. [Core evidence, predictive intervals and local refits](../../comparisons/wrapped-angular-covariance/core-reinspection/README.md) · [Preceding 57-site map](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c/eruptions/toya)
