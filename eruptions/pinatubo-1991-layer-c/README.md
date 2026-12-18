# Mount Pinatubo climactic eruption

**Eruption age** 15 June 1991 CE · **Mapped fallout** Climactic Layer C airfall. [Dating reference](https://pubs.usgs.gov/pinatubo/paladio/index.html)

This case follows the climactic Layer C fall, from measured sections in Luzon to thicknesses and bounds in the South China Sea. The closest accepted thickness is 26 cm at a site 8.7 km southwest of the vent.

**How complete is Layer C?** Only four of [52 linked markers](../../comparisons/phase-fields/sources/README.md#pinatubo) have positive A, B, C1 and C2 readings from the same survey season. None of the four has a verified D reading. Offshore, a bulk bed can include ash of uncertain phase. At [SO-132-13](../../comparisons/phase-fields/distal/READINGS.md) the authors report 31 mm of bulk ash and just 1 mm of basal unit I. The fit uses the bulk bed once.

The 235 records include 43 offshore reports. [Omitting four indirect reports](../../data/audits/Pinatubo-1991/reaudit/README.md#which-offshore-records-affect-the-reconstruction) in a sensitivity test lowered the integral of the median map from 5.42 to 4.73 km³. That contrast measures dependence on those readings. It cannot separate the phases.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 235 | 147 | 31 | 39 | 18 |

[Reported CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-reported.csv) · [Fitting CSV](../../data/inputs/pinatubo-1991-layer-c-field-review-fitting.csv) · [Field audit](../../data/audits/Pinatubo-1991/reaudit/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **5.42** | 4.32–6.94 | 4.52–8.41 | 0.968 | 94.9% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Pinatubo climactic eruption. Solid median isopachs for 15 June 1991 CE at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 207 of 235 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 8 cm innermost level encloses the vent and 78 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

The nearest station lies outside the high contours around the vent. The local direction rule retains the existing field here. The closest 13 cm crossing is 4.25 km away, compared with 2.61 km for the experimental tilt. These diagnostic levels exceed the 8 cm publication limit. [Compare the 12–14 cm contours](../../comparisons/wrapped-angular-covariance/local-direction/README.md#pinatubo)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 5.42 |
| Multi-segment exponential | 5.24 |
| Power law | 40.4 |
| Weibull | 5.08 |

The three continuations use 23 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 35.8 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Pinatubo climactic eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The revised median stays above 13 cm along the first 6 km due west of the vent. The proximal shape there is conditional on the extrapolation across the gap in observations. [Sampled westward transect](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/source-transects.csv)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/pinatubo-1991-layer-c)
