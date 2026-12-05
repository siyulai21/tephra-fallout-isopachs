# Mount Tambora eruption

**Eruption age** April 1815 CE · **Mapped fallout** Primary tephra fallout. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=264040)

The fitting table uses the inclusion flags supplied with the original thickness survey.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 26 | 26 | 0 | 0 | 0 |

[Fitting CSV](../../data/eruptions/Tambora_tephra.csv) · [Source and inclusion flags](../../data/eruptions/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **119** | 88.2–163 | 84.6–227 | 1.352 | 95.8% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Tambora eruption. Solid median isopachs for April 1815 CE at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 21 of 26 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 64 cm innermost level encloses the vent and 1 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 119 |
| Multi-segment exponential | 108 |
| Power law | 251 |
| Weibull | 104 |

The three continuations use 19 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 159 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Tambora eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Sparse distal and offshore coverage leaves the total sensitive to the assumed thinning law.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/tambora)
