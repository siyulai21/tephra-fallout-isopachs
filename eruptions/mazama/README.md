# Mazama

The accepted edition includes the 5 mm bed at Bolan Lake. The review of Young’s site positions registers 358 cm at section 95, 75 cm at 134 and a minimum of 2,000 cm at 150. Sections 97 and 116 retain their own readings at the reviewed positions. [Bolan Lake audit](../../data/audits/Mazama/principal-ranges/README.md#bolan-lake-addition)

## Principal thickness dataset

The accepted input has **304 observations**, including 47 point thicknesses, 132 reported minima, 96 upper limits and 29 ranges. Each minimum enters at its stated thickness. [Reported thicknesses and bounds](../../data/eruptions/Mazama_young_centroids.csv) · [Fitting CSV](../../data/eruptions/Mazama_young_centroids_minimum_fit.csv) · [Source audit](../../data/audits/Mazama/young-marker-review/README.md)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **102** | 75.3–143 | 82.5–206 | 1.211 | 93.1% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Mazama. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 279 of 304 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 102 |
| Multi-segment exponential | 91.7 |
| Power law | 470 |
| Weibull | 104 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mazama. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The Crater Lake rim readings constrain the near-source field. The broader isopachs open north and east. Bolan Lake is a southwestern control. Sparse observations on the opposite flank limit how tightly the model can locate its outer boundary.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/mazama)
