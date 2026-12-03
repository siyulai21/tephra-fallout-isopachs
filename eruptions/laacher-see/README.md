# Laacher See airfall

The eruption dispersed ash from the East Eifel about 13,000 years ago. The second review reconciles LSTbase entries with primary section and core logs across central and northern Europe.

## Principal thickness dataset

The accepted input has **149 observations**, including 79 point thicknesses, 9 reported minima, 8 upper limits and 53 ranges. Each minimum enters at its stated thickness. [Reported thicknesses and bounds](../../data/eruptions/Laacher_See_second_review.csv) · [Fitting CSV](../../data/eruptions/Laacher_See_second_review_fit.csv) · [Source audit](../../data/audits/Laacher-See/second-review/README.md)

![Laacher See primary fall thickness observations](observations/overview.png)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **18.8** | 13.4–27.1 | 14.6–34.9 | 1.616 | 97.6% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Laacher See airfall. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 85 of 149 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 18.8 |
| Multi-segment exponential | 17.7 |
| Power law | 41.5 |
| Weibull | 17.4 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Laacher See airfall. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Thick proximal contours open into a northeast-trending field. The southwestern extent remains weakly constrained. With Plansee held out, the preserved-bed median is 0.165 cm and the probability of satisfying its 0.8 cm ceiling is 95.4%. [Plansee and the other interpreted ceilings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/laacher-see-audit-deletions.csv)

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/laacher-see)
