# Sakurajima Satsuma eruption

**Eruption age** 12.8 cal ka BP · **Mapped fallout** Combined primary airfall of Satsuma Tephra (P14). [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The P14 survey combines outcrop, excavation and core records. Five incomplete sections enter at their reported minima, including three beyond 25 km.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 57 | 50 | 5 | 2 | 0 |

[Reported CSV](../../data/inputs/sakurajima-satsuma-p14-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-satsuma-p14-fitting.csv) · [Field audit](../../data/audits/Sakurajima-Satsuma/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **7.21** | 5.06–11.1 | 5.29–44.1 | 0.962 | 100.0% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Sakurajima Satsuma eruption. Solid median isopachs for 12.8 cal ka BP at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 8 cm outer isopach encloses 52 of 57 modeled records. The 32 cm innermost level encloses the vent and 10 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

**Geological review. Use this feature with caution.** Only the northern corners show 16 cm and the 32 cm arc clips the south edge after passing eastern beds of 14–50 cm. The 32 cm loop closes in the bay while the 8 and 16 cm arcs leave the frame southward across a sampling gap. Tanegashima supports the southern 8 cm reach, though the map gives 9 cm at a 15 cm minimum and the western 8–32 cm arcs have few checks. Withhold Tanegashima as a group and compare the southern 8 and 16 cm limits.

### Direction and field support

The largest gap between station bearings spans 41.4° clockwise from 326.6°. It accounts for **0.477 km³ (6.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 123 km | 163.5° | 0/44 | 0/4 | 2 | 0 |
| 16 | 78 km | 165.0° | 3/32 | — | 8 | 0 |
| 32 | 33.2 km | 169.5° | 7/15 | — | 2 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 7.21 |
| Multi-segment exponential | 5.56 |
| Power law | 699 |
| Weibull | 4.93 |

The three continuations use 9 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 696 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima Satsuma eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal contours have a steeper northwest edge. The intermediate and outer curves open southeastwards. Offshore sectors between the measured and bounded stations depend on the fitted continuation.

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-satsuma)
