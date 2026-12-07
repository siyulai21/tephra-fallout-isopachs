# Sakurajima An-ei eruption

**Eruption age** 1779–1782 CE · **Mapped fallout** P2 airfall. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

P2 pumice-fall stations constrain the main eastward field from Sakurajima. P2-L26 records 85 cm and is the only measured section west of the vent.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 74 | 72 | 0 | 0 | 2 |

[Reported and fitting CSV](../../data/inputs/sakurajima-anei-p2-observations.csv) · [Audit provenance](../../data/audits/Sakurajima-historical/anei/provenance.json) · [Field audit](../../data/audits/Sakurajima-historical/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **4.28** | 1.96–10.9 | 1.82–275 | 1.789 | 87.5% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Sakurajima An-ei eruption. Solid median isopachs for 1779–1782 CE at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 4 cm outer isopach encloses 67 of 74 modeled records. The 128 cm innermost level encloses the vent and 7 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 4.28 |
| Multi-segment exponential | 6.53 |
| Power law | 43.3 |
| Weibull | 43.3 |

The three continuations use 24 shared contour ranks selected using the site-bracket screen. The finite-Earth power law assigns 42.6 km³ beyond the outer anchor. Its infinite-plane tail diverges. The data leave the Weibull scale unidentified. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Sakurajima An-ei eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 4 cm line reaches 11.54 km west. In the archived omission study, removing P2-L26 moved that edge by about 50 m and gave a preserved-bed forecast of 203 cm at the omitted site, where 85 cm was measured. The thin eastern closure is farther from the measured network. [Western deletion and crossings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/anei-western-omission.csv)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/sakurajima-anei)
