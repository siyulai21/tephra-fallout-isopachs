# Sakurajima An-ei eruption

**Eruption age** 1779–1782 CE · **Mapped fallout** P2 airfall. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The November 1779 P2 fall is recorded in pumice sections on Sakurajima, archaeological sites in Kyushu, a Kagoshima Bay core and contemporary ashfall accounts across Japan. The 97 observations include 23 added in the second review. A 45 cm soil pit provides a second measured section west of the vent. Only five quantitative accounts beyond Kyushu constrain the northeastern reach. [Field audit and original sources](../../data/audits/Sakurajima-historical/anei/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 97 | 84 | 5 | 1 | 7 |

Five minima enter the fit as point observations at the reported depth. Seven ranges retain both endpoints. A western section with older and younger marker beds supplies one conditional ceiling of 150 cm. The inferred ceiling depends on retention of the deposit in the intervening soil. [Reported CSV](../../data/inputs/sakurajima-anei-second-review-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-anei-second-review-fitting.csv) · [Field decisions](../../data/audits/Sakurajima-historical/anei/localities.csv) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **3.46** | 1.45–9.3 | 1.39–229 | 1.790 | 87.3% |

The preceding 97-observation fit integrated to 3.67 km³. The map and pointwise quartile integrals pass their integration checks. The upper end of the conditional 95% volume interval differs by 4.9% between two populations of 16,384 draws. Taking both to 65,536 gives an upper endpoint of 216 km³. The far tail therefore remains highly uncertain even when the numerical checks pass. [Matched model comparison](../../comparisons/wrapped-angular-covariance/local-direction/README.md#an-ei) · [Preceding 97-site fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4466be6befe44652a3c1661bf16e89b79f32297e/eruptions/sakurajima-anei)

The geographic score and coverage are the original packet metrics and include fitted minima as points. The field-validation table scores the five minima separately as exceedances. Coverage for measured beds alone is 86.4% across the geographic folds. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out forecasts](results/wrapped-angular-covariance/heldout.csv.gz) · [Field validation](../../comparisons/field-validation.csv)

**The distant records matter.** Withholding the farthest quarter removes all five quantitative accounts beyond Kyushu. The direct map then predicts less than 0.0004 cm at each place. Extending the training survey’s final exponential slope puts still less ash there. The [historical evidence check](../../comparisons/distal-tails/ANEI.md) traces the units, accumulation surfaces and influence of the four point depths and one range.

## Isopachs at three scales

![Median P2 fallout in centimetres at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 4 cm outline encloses 88 of 97 fitted sites. The 128 cm inner contour encloses the vent and 10 sites in the same footprint. The observation atlas shows the five distal measurements beyond Kyushu. The field between those accounts and Kyushu lies mainly below the plotted 4 cm level. Circles mark point thicknesses and fitted minima, squares mark ranges and the downward triangle marks the conditional ceiling. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map record](results/wrapped-angular-covariance/deposit.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 3.46 |
| Multi-segment exponential | 0.249 |
| Power law | 1.43 |
| Weibull | 0.359 |

The three fitted laws use 17 shared contour ranks spanning 9.51–152 cm under the survey-majority screen. The power law assigns 1.25 km³ outside its outer anchor on the finite Earth. Its infinite-plane integral diverges. The choice of contour screen has a large effect on the extrapolations. Both screens and their tail diagnostics are archived. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Integration rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the estimated P2 bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The Kurokami observatory excavation exposes about 100 cm of P2. Seven sections in a 1964 grain-size survey preserve 20–300 cm, including local contrasts across rugged lava. The village inquiry gives Sudaki 18–21 cm. Ijichi gives two local depth bands at Kohama, represented once by 90–180 cm. The 45 cm western pit has a tabulated section and a separately registered position. The second western section has a bracketed soil interval. Independent dates or new glass analyses would strengthen the correlations there. [Source and site decisions](../../data/audits/Sakurajima-historical/anei/README.md) · [Western pit map](../../data/sources/sakurajima-historical/anei-review/position-review/README.md)

With both surveys fitted under the same current rule, the 4 cm contour moves from 11.5 to 12.2 km due west and from 37.1 to 41.2 km east-northeast. Omitting three historical minima tied to the same 0.9 cm account extends the east-northeast reach to 58.3 km. Omitting the seven 1964 sections brings it back to 29.5 km. At Kohama the regional median of 52 cm falls below the 90–180 cm local historical range. Eighteen non-fitted sites document the reach of the ash or the limits of local preservation. [Field interpretations and sensitivity table](../../data/audits/Sakurajima-historical/anei/README.md#how-the-interpretations-affect-the-map) · [All 16 refits](../../data/audits/Sakurajima-historical/anei/interpretation-refits.csv) · [Non-fitted site predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding 74-observation case](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8bcef9e98d0277b867ced47ff5a393808e1f64be/eruptions/sakurajima-anei)
