# Laacher See eruption

**Eruption age** 13,006 ± 9 cal yr BP · **Mapped fallout** Lower, middle and upper Laacher See Tephra airfall. [Dating reference](https://doi.org/10.1038/s41586-021-03608-x)

The eruption dispersed ash from the East Eifel. The second review reconciles LSTbase entries with primary section and core logs across central and northern Europe.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 149 | 79 | 9 | 8 | 53 |

[Reported CSV](../../data/inputs/laacher-see-second-review-reported.csv) · [Fitting CSV](../../data/inputs/laacher-see-second-review-fitting.csv) · [Field audit](../../data/audits/Laacher-See/second-review/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **18.8** | 13.4–27.1 | 14.5–35.3 | 1.616 | 97.6% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Laacher See eruption. Solid median isopachs for 13,006 ± 9 cal yr BP at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 85 of 149 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 256 cm innermost level encloses the vent and 9 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 18.8 |
| Multi-segment exponential | 17.7 |
| Power law | 41.5 |
| Weibull | 17.4 |

The three continuations use 38 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 25.2 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Laacher See eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Thick proximal contours open into a northeast-trending field. The southwestern extent remains weakly constrained. With Plansee held out, the preserved-bed median is 0.165 cm and the probability of satisfying its 0.8 cm ceiling is 95.4%. [Plansee and the other interpreted ceilings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/laacher-see-audit-deletions.csv)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/laacher-see)
