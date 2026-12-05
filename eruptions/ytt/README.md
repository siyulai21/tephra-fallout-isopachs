# Youngest Toba Tuff eruption (YTT)

**Eruption age** 73.88 ± 0.32 ka · **Mapped fallout** Primary YTT airfall. [Dating reference](https://doi.org/10.1073/pnas.1208178109)

The second review retains 109 observations from 257 reviewed site, sample and comparison records. Haranggaol contributes a minimum of 250 cm. The central Lake Malawi core supplies a conditional 0.1 cm ceiling based on same-core shard counts. [Lake Malawi profile and transfer assumptions](../../data/audits/YTT/second-review/malawi-profile.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 109 | 71 | 3 | 19 | 16 |

[Reported thicknesses and bounds](../../data/eruptions/YTT_second_review.csv) · [Fitting CSV](../../data/eruptions/YTT_second_review_minimum_fit.csv) · [Source audit](../../data/audits/YTT/second-review/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **1,703** | 1,150–2,531 | 1,249–3,364 | 1.619 | 90.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Youngest Toba Tuff eruption (YTT). Solid median isopachs for 73.88 ± 0.32 ka at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 98 of 109 modeled records. At the 1 cm minimum, coverage is below the 90% target. The 256 cm innermost level encloses the vent and 1 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 1,703 |
| Multi-segment exponential | 1,585 |
| Power law | 2,331 |
| Weibull | 1,647 |

The three continuations use 18 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 983 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Youngest Toba Tuff eruption (YTT). Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The proximal contours follow the lake axis and the southwestern contours broaden around the marine sections. The due-north sector has no quantitative locality. The thin northern margin and integrated distal volume depend on extrapolation.

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/ytt)
