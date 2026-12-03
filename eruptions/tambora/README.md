# Tambora fallout reconstruction

The accepted input contains 26 point measurements under the supplied inclusion flags. [Source and fitting inputs](../../data/eruptions/README.md)

## Principal thickness dataset

The accepted input has **26 observations**, including 26 point thicknesses, 0 reported minima, 0 upper limits and 0 ranges. Each minimum enters at its stated thickness. [Fitting CSV](../../data/eruptions/Tambora_tephra.csv)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **119** | 88.2–163 | 82.5–225 | 1.352 | 95.8% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Tambora fallout reconstruction. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 21 of 26 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 119 |
| Multi-segment exponential | 108 |
| Power law | 251 |
| Weibull | 104 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Tambora fallout reconstruction. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The outer plotted contour encloses 21 of the 26 measurements at the 1 cm display floor. Sparse distal and offshore coverage leaves the total sensitive to the assumed thinning law.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/tambora)
