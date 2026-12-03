# Youngest Toba Tuff (YTT) fallout reconstruction

The second review retains 109 observations from 257 reviewed site, sample and comparison records. Haranggaol contributes a minimum of 250 cm. The central Lake Malawi core supplies a conditional 0.1 cm ceiling based on same-core shard counts. [Lake Malawi profile and transfer assumptions](../../data/audits/YTT/second-review/malawi-profile.md)

## Principal thickness dataset

The accepted input has **109 observations**, including 71 point thicknesses, 3 reported minima, 19 upper limits and 16 ranges. Each minimum enters at its stated thickness. [Reported thicknesses and bounds](../../data/eruptions/YTT_second_review.csv) · [Fitting CSV](../../data/eruptions/YTT_second_review_minimum_fit.csv) · [Source audit](../../data/audits/YTT/second-review/README.md)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **1,619** | 1,081–2,511 | 1,187–6,647 | 1.629 | 90.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Youngest Toba Tuff (YTT) fallout reconstruction. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 98 of 109 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 1,619 |
| Multi-segment exponential | 1,507 |
| Power law | 2,218 |
| Weibull | 1,550 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Youngest Toba Tuff (YTT) fallout reconstruction. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal contours follow the lake axis and the southwestern contours broaden around the marine sections. The due-north sector has no quantitative locality. The thin northern margin and integrated distal volume depend on extrapolation.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/ytt)
