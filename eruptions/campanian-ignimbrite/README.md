# Campanian Ignimbrite airfall

The eruption at Campi Flegrei about 39,900 years ago produced Plinian and co-ignimbrite fallout. The second review covers both processes and accepts 194 readings at 192 positions. The evidence includes phase-resolved sections and geographically correlated distal beds.

## Principal thickness dataset

The accepted input has **194 observations**, including 135 point thicknesses, 53 reported minima, 1 upper limits and 5 ranges. Each minimum enters at its stated thickness. [Reported thicknesses and bounds](../../data/eruptions/Campanian_Ignimbrite_second_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_second_review_fit.csv) · [Source audit](../../data/audits/Campanian-Ignimbrite/second-review/README.md)

![Campanian Ignimbrite primary airfall observations](observations/overview.png)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **473** | 323–743 | 355–1,740 | 2.316 | 78.7% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Campanian Ignimbrite airfall. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 192 of 194 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 473 |
| Multi-segment exponential | 482 |
| Power law | 22,373 |
| Weibull | 243 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Campanian Ignimbrite airfall. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The northeastern field joins the Mediterranean and eastern European observations. With Black Sea core BSC_721 withheld, the fit predicts a preserved bed of 3.76 cm against 0.1 cm measured there. The power-law extrapolation puts 99.5% of its volume beyond the outer fitted contour. [Named archive holdouts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/campanian-ignimbrite-audit-deletions.csv)

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/campanian-ignimbrite)
