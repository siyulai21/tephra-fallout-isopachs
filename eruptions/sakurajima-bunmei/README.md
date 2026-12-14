# Sakurajima Bunmei eruption

**Eruption age** 1471–1476 CE · **Mapped fallout** P3 Plinian airfall. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The P3 pumice-fall sections extend northeast onto Kyushu. The incomplete 250 cm section enters at its reported minimum. Northern proximal deposits locally include density-current interbeds. A northern Kagoshima Bay core records 8 cm of fallout.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 113 | 104 | 1 | 3 | 5 |

[Reported CSV](../../data/inputs/sakurajima-bunmei-p3-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-bunmei-p3-fitting.csv) · [Audit provenance](../../data/audits/Sakurajima-historical/bunmei/provenance.json) · [Field audit](../../data/audits/Sakurajima-historical/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.596** | 0.371–1.06 | 0.432–10.7 | 1.481 | 90.8% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Sakurajima Bunmei eruption. Solid median isopachs for 1471–1476 CE at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 4 cm outer isopach encloses 108 of 113 modeled records. The 128 cm innermost level encloses the vent and 15 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.596 |
| Multi-segment exponential | 0.379 |
| Power law | 9.4 |
| Weibull | 0.8 |

The three continuations use 15 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 9.15 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima Bunmei eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 128 cm contour rounds both flanks of the source and the regional contours elongate east-northeast. The posterior, whole-Earth integration, volume draws and geographic folds pass their recorded numerical checks. [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Field study, Table 3](https://doi.org/10.3389/feart.2022.988373)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-bunmei)
