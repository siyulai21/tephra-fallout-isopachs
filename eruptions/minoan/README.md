# Minoan

The fitting target combines primary Plinian and co-ignimbrite fallout. The audit separates reported fallout intervals from flow material and records where a recovered core gives only a minimum.

## Principal thickness dataset

The accepted input has **101 observations**, including 92 point thicknesses, 9 reported minima, 0 upper limits and 0 ranges. Each minimum enters at its stated thickness. [Reported thicknesses and bounds](../../data/eruptions/Minoan_tephra.csv) · [Fitting CSV](../../data/eruptions/Minoan_tephra_minimum_fit.csv) · [Source audit](../../data/audits/Minoan/README.md)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **29.2** | 22.2–39.6 | 21.5–58.2 | 1.526 | 94.0% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Minoan. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 90 of 101 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 29.2 |
| Multi-segment exponential | 26.2 |
| Power law | 214 |
| Weibull | 24.2 |

The alternatives use the shared contour band with majority survey coverage. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Minoan. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal map draws on the marine measurements around Santorini. The broad eastern Mediterranean field averages across phases with different dispersal directions. The fitted thickness cannot distinguish their individual contributions.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/minoan)
