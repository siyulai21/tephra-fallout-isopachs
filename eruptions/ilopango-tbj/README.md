# Ilopango Tierra Blanca Joven eruption (TBJ)

**Eruption age** 431 ± 2 CE (Smith et al.) · **Mapped fallout** Total primary airfall. [Dating reference](https://doi.org/10.1073/pnas.2003008117)

Petapilla 2 uses McNeil’s field position for the pond, 5.19 km northwest of the workbook position, for the same 0.35 cm bed. Dull et al. proposed an alternative eruption date of 539–540 CE. [Chronology discussion](../../data/audits/Ilopango-TBJ/reaudit/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 168 | 65 | 84 | 5 | 14 |

[Reported CSV](../../data/inputs/ilopango-tbj-petapilla-reported.csv) · [Fitting CSV](../../data/inputs/ilopango-tbj-petapilla-fitting.csv) · [Field audit](../../data/audits/Ilopango-TBJ/petapilla/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **37.5** | 22.2–65.6 | 16.4–215 | 1.696 | 92.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Ilopango Tierra Blanca Joven eruption (TBJ). Solid median isopachs for 431 ± 2 CE (Smith et al.) at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 8 cm outer isopach encloses 152 of 168 modeled records. The 128 cm innermost level encloses the vent and 6 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 37.5 |
| Multi-segment exponential | 32 |
| Power law | 760 |
| Weibull | 38.7 |

The three continuations use 22 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 737 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Ilopango Tierra Blanca Joven eruption (TBJ). Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The contours open to the southeast and thin more steeply north of the caldera. Thin fallout outside the measured northern flank remains sensitive to the fitted continuation.

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/ilopango-tbj)
