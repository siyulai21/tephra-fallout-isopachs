# Mount Mazama climactic eruption

**Eruption age** 7,682–7,584 cal yr BP · **Mapped fallout** Primary climactic airfall. [Dating reference](https://doi.org/10.1177/0959683615576230)

The accepted edition includes the 5 mm bed at Bolan Lake. The review of Young’s site positions registers 358 cm at section 95, 75 cm at 134 and a minimum of 2,000 cm at 150. Sections 97 and 116 retain their own readings at the reviewed positions. [Bolan Lake audit](../../data/audits/Mazama/principal-ranges/README.md#bolan-lake-addition)

**Which pumice counts?** All 106 sites retained directly from [Young’s Appendix 1](../../comparisons/phase-fields/sources/README.md#mazama) use the upper pumice alone as a minimum. Parts of the lower pumice may predate the climax. In a [sensitivity test](../../comparisons/phase-fields/mazama/README.md#how-far-does-changing-the-inputs-reach), adding the lower pumice at 97 paired sections shifted the fitted median by at least 10% at 35 of the other 207 sites. At [Mount Bachelor](../../comparisons/phase-fields/mazama/CONTACTS.md#mount-bachelor) the accepted minimum is 44 cm. Counting the overlying ash would give 51.6 cm if the contact and attribution hold.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 304 | 47 | 132 | 96 | 29 |

[Reported CSV](../../data/inputs/mazama-young-sections-reported.csv) · [Fitting CSV](../../data/inputs/mazama-young-sections-fitting.csv) · [Field audit](../../data/audits/Mazama/young-marker-review/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **105** | 77.2–148 | 84–213 | 1.211 | 93.1% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Mazama climactic eruption. Solid median isopachs for 7,682–7,584 cal yr BP at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 278 of 304 modeled records. The 1024 cm innermost level encloses the vent and 2 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 105 |
| Multi-segment exponential | 94.8 |
| Power law | 395 |
| Weibull | 372 |

The three continuations use 37 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 321 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Mazama climactic eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The Crater Lake rim readings constrain the near-source field. The broader isopachs open north and east. Bolan Lake is a southwestern control. Sparse observations on the opposite flank limit how tightly the model can locate its outer boundary.

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/mazama)
