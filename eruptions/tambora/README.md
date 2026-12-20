# Mount Tambora eruption

**Eruption age** April 1815 CE · **Mapped fallout** Primary tephra fallout. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=264040)

**Provisional source evidence.** The released survey enters 26 rows as points according to the supplied inclusion flags. The [site-by-site review](../../data/audits/tambora-1815/README.md) identifies two coordinate discrepancies, a non-detection without a numerical limit, assigned dust depths and several marine mixtures. The volume interval is conditional on the original choices. The [25 alternative surveys and controls](../../data/audits/tambora-1815/legacy/README.md) quantify sensitivity to some of these decisions. No revised edition has been adopted.

**Which phases are included?** The [land review](../../comparisons/phase-fields/sources/README.md#tambora) assigns the 20 cm at Tandjung Sarokaja to F-5 alone. F-1 may predate April. The current survey cannot establish a complete April total at each locality.

## Principal thickness dataset

| Accepted observations | Fitted as points | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 26 | 26 | 0 | 0 | 0 |

[Reported and fitting CSV](../../data/inputs/tambora-supplied-observations.csv) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **119** | 88.2–163 | 84.6–227 | 1.352 | 95.8% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Tambora eruption. Solid median isopachs for April 1815 CE at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 21 of 26 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 64 cm innermost level encloses the vent and 1 modeled record in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The 64 cm loop misses Sanggar’s reported 90 cm and the clipped 32 cm arc encloses Bima’s 10 cm east of the vent. The 16–64 cm loops widen westward toward Lombok while the clipped 2–8 cm arcs have few southern checks. The 16–64 cm loops favour the sampled west, while 1–8 cm extend across a broad gap south and east of Sumbawa. Compare east and south contour distances across the existing alternatives for mixed marine ash and disputed coordinates.

### Direction and field support

The largest gap between station bearings spans 59.1° clockwise from 286.5°. It accounts for **26.2 km³ (22.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 910 km | 268.5° | 0/21 | — | 0 | 0 |
| 2 | 723 km | 268.5° | 0/21 | — | 0 | 0 |
| 4 | 565 km | 268.5° | 1/20 | — | 0 | 0 |
| 8 | 430 km | 268.5° | 0/14 | — | 0 | 0 |
| 16 | 312 km | 268.5° | 2/11 | — | 2 | 0 |
| 32 | 199 km | 270.0° | 1/5 | — | 3 | 0 |
| 64 | 52.9 km | 279.0° | 1/2 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 119 |
| Multi-segment exponential | 108 |
| Power law | 251 |
| Weibull | 104 |

The three continuations use 19 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 159 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Tambora eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Sparse distal and offshore coverage leaves the total sensitive to the assumed thinning law.

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/tambora)
