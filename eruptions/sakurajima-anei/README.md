# Sakurajima An-ei (1779–1782), P2 airfall

P2 pumice-fall stations constrain the main eastward field from Sakurajima. P2-L26 records 85 cm and is the only measured section west of the vent.

## Principal thickness dataset

The accepted input has **74 observations**, including 72 point thicknesses, 0 reported minima, 0 upper limits and 2 ranges. Each minimum enters at its stated thickness. [Fitting CSV](../../data/eruptions/Sakurajima_Anei.csv) · [Source audit](../../data/audits/Sakurajima-historical/anei/provenance.json)

[Principal input maps, numbered detail plates and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **4.28** | 1.96–10.9 | 1.87–346 | 1.789 | 87.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Full deposits and near-vent detail

![Sakurajima An-ei (1779–1782), P2 airfall. Solid median isopachs at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 71 of 74 accepted records. The three panels use shaded relief at their respective scales. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 4.28 |
| Multi-segment exponential | 6.53 |
| Power law | 43.3 |
| Weibull | 43.3 |

The alternatives use the station-bracket screen. A contiguous band did not pass the stronger survey-coverage screen. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima An-ei (1779–1782), P2 airfall. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 4 cm line reaches 11.54 km west. Removing P2-L26 moves that edge by about 50 m. The preserved-bed forecast at the omitted site is still high at 203 cm against 85 cm measured. The thin eastern closure is farther from the measured network. The Weibull scale is unidentified, and its principal volume equals the power-law estimate on this input. [Western deletion and crossings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/anei-western-omission.csv)

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-anei)
