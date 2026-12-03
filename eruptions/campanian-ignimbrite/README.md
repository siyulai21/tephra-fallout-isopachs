# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

The second review accepts 194 readings at 192 positions, including phase-resolved sections and geographically correlated distal beds.

The northern flank has two defensible reconstructions on this audit. Allowing compact and wind-transported fallout reduces the area above 1 cm in the northwestern and northern sectors from 1.36 to 0.72 million km². The 1 cm line still encloses 192 of 194 readings. Auel and Dehner establish fallout in the Eifel, with no measured bulk-bed thickness there. [Compare the maps and geographic holdouts](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Tighter two-reach map and four volume estimates](results/wrapped-two-reach/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 194 | 135 | 53 | 1 | 5 |

[Reported thicknesses and bounds](../../data/eruptions/Campanian_Ignimbrite_second_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_second_review_fit.csv) · [Source audit](../../data/audits/Campanian-Ignimbrite/second-review/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **473** | 323–743 | 355–1,740 | 2.316 | 78.7% |
| [Wrapped, two transport reaches](results/wrapped-two-reach/README.md) | **392** | 251–637 | 259–1,390 | 2.307 | 77.6% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Campanian Ignimbrite eruption (Campi Flegrei). Two-reach median isopachs for 39.85 ± 0.14 ka at full-deposit, proximal and intermediate scales.](results/wrapped-two-reach/deposit.png)

The two-reach 1 cm outline encloses 192 of 194 accepted records. Circles show point thicknesses, downward triangles show upper limits, and squares show ranges. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Two-reach median grid](results/wrapped-two-reach/median-grid.npz) · [Map and DEM record](results/wrapped-two-reach/deposit.json)

<details>
<summary>Released catalogue fit at the same three scales</summary>

![Campanian Ignimbrite. Released wrapped median isopachs on the current audit.](results/wrapped-angular-covariance/deposit.png)

[Released median grid](results/wrapped-angular-covariance/median-grid.npz) · [Released map and DEM record](results/wrapped-angular-covariance/deposit.json)

</details>

### The northwestern boundary

![Matched maps of the earlier audit, the released fit on the revised audit, and the two-reach field on the same revised audit.](../../comparisons/wrapped-angular-covariance/campanian-flank/campanian-flank.png)

A newly accepted 0.1 cm bed in the Black Sea shifts the preferred thinning scale across bearings. The new audit also includes a 12 cm bed west of the vent in the Tyrrhenian Sea. The two-reach fit preserves that bed and pulls the 1 cm contour due north from 1,634 to 1,069 km. In the central Baltic its median is 0.60 cm and its conditional probability of exceeding 1 cm is 41%. [Point and sector uncertainty](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md#how-much-the-flank-moves)

## Thickness–√area extrapolations

| Bulk volume calculation | Released, km³ | Two reaches, km³ |
|---|---:|---:|
| Whole-Earth integration | 473 | 392 |
| Multi-segment exponential | 482 | 370 |
| Power law | 22,373 | 12,267 |
| Weibull | 243 | 273 |

The alternatives use the shared contour-band rule with majority survey coverage. [Two-reach contour ranks](results/wrapped-two-reach/volume-methods/contour-selection.csv) · [Released laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Released thickness–√area curves](results/wrapped-angular-covariance/volume-methods/thickness-area.png) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Campanian Ignimbrite eruption (Campi Flegrei). Two-reach thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-two-reach/volume-methods/thickness-area.png)

## Evidence and checks

The northeastern field joins the Mediterranean and eastern European observations. With Black Sea core BSC_721 withheld, the released fit predicts a preserved bed of 3.76 cm and the two-reach fit predicts 3.66 cm, against 0.1 cm measured. In the power-law extrapolation, the distal tail supplies 99.5% of the released volume and 98.6% of the two-reach volume. [Paired named-site holdouts](../../comparisons/wrapped-angular-covariance/campanian-flank/omitted-predictions.csv) · [Two-reach site fits](results/wrapped-two-reach/measured-sites.csv.gz)

[Released site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/campanian-ignimbrite)
