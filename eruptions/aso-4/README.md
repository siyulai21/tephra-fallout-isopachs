# Aso-4 caldera-forming eruption

**Eruption age** 86.4 ± 1.1 ka · **Mapped fallout** Primary Aso-4 tephra fallout. [Dating reference](https://doi.org/10.1016/j.jquageo.2019.01.005)

Four Ulleung Basin cores extend the northern evidence to 441–515 km. Their tabulated bed spans are 0.8, 0.6, 3.0 and 3.0 cm. IODP Hole U1429B supplies a 27 cm bed in the East China Sea.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 92 | 88 | 3 | 1 | 0 |

[Reported thicknesses and bounds](../../data/eruptions/Aso-4_ulleung.csv) · [Fitting CSV](../../data/eruptions/Aso-4_ulleung_minimum_fit.csv) · [Source audit](../../data/audits/Aso-4/ulleung/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **559** | 339–981 | 361–2,784 | 1.214 | 96.6% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Aso-4 caldera-forming eruption. Solid median isopachs for 86.4 ± 1.1 ka at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The full-deposit panel shows the 1 cm outline enclosing 92 of 92 accepted records. Circles show point thicknesses, downward triangles show upper limits, and squares show ranges. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 559 |
| Multi-segment exponential | 504 |
| Power law | 1,043 |
| Weibull | 581 |

The alternatives use the station-bracket screen. A contiguous band did not pass the stronger survey-coverage screen. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Aso-4 caldera-forming eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The middle contours retain the east-to-northeast axis. The southern margin crosses a sparse marine sector. A 15 cm core southeast of the vent and thinner and bounded neighboring cores constrain that margin locally.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/aso-4)
