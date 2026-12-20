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

**Geological review. Use this feature with caution.** The 8–128 cm arcs leave the frame to the north or east, and the 256 cm loop fits thick eastern beds but encloses 100 cm at Brohltal. The clipped 1–32 cm lines match southwest maar ranges broadly, but the 64–256 cm loops turn northeast and leave 100 cm at Mönchhof outside 16 cm. The 32–256 cm lines crowd the vent and 1–16 cm spread northeast, where the 1 cm loop encloses three 0.5 cm ceilings. Check the Mönchhof section and compare the 1 cm boundary with the northeastern lake ceilings and off-frame beds at Rosenow and Horst.

### Direction and field support

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.233 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 526 km | 64.5° | 11/50 | 1/9 | 3 | 8 |
| 2 | 414 km | 66.0° | 15/37 | 0/8 | 2 | 0 |
| 4 | 319 km | 66.0° | 2/23 | 0/8 | 0 | 3 |
| 8 | 240 km | 67.5° | 3/19 | 0/7 | 2 | 0 |
| 16 | 175 km | 69.0° | 2/15 | 0/6 | 1 | 1 |
| 32 | 122 km | 69.0° | 2/13 | 0/6 | 1 | 1 |
| 64 | 76.9 km | 70.5° | 1/10 | 0/2 | 2 | 0 |
| 128 | 32.6 km | 75.0° | 1/8 | 0/2 | 1 | 0 |
| 256 | 12.1 km | 88.5° | 1/6 | 0/1 | 1 | 0 |

<!-- end of generated contour table -->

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
