# Aso-4 caldera-forming eruption

**Eruption age** 86.4 ± 1.1 ka · **Mapped fallout** Primary Aso-4 tephra fallout. [Dating reference](https://doi.org/10.1016/j.jquageo.2019.01.005)

ODP Hole 797B in the Yamato Basin contains a 3 cm Aso-4 bed. At Yasuda on the Oga Peninsula, the sea cliff preserves 15 cm of primary, silt-admixed ash, and a nearby bioturbated section supplies a 7 cm upper bound. Marine cores now constrain the measured field from the northern Okinawa Trough to 164.4463° E in the northwest Pacific. [Source audit](../../data/audits/Aso-4/occurrence-review/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 117 | 90 | 3 | 9 | 15 |

[Reported thicknesses and bounds](../../data/eruptions/Aso-4_occurrence_review.csv) · [Fitting CSV](../../data/eruptions/Aso-4_occurrence_review_fit.csv) · [Source audit](../../data/audits/Aso-4/occurrence-review/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **605** | 357–1,093 | 382–3,173 | 1.326 | 91.9% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Case volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Aso-4 caldera-forming eruption. Solid median isopachs for 86.4 ± 1.1 ka at full-deposit, proximal and intermediate scales.](results/wrapped-angular-covariance/deposit.png)

The 1 cm median outline encloses all 117 accepted positions, including sites with an upper limit. Circles show point thicknesses, downward triangles show upper limits, and squares show ranges. The whole-Earth volume includes the thinner field outside the plotted isopachs. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and DEM record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 605 |
| Multi-segment exponential | 544 |
| Power law | 1,164 |
| Weibull | 838 |

The alternatives use the station-bracket screen. A contiguous band did not pass the stronger survey-coverage screen. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Aso-4 caldera-forming eruption. Thickness versus square root of area with extrapolations and bulk volumes.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 2.5 cm Shatsky bed and 32 cm CSH1 bed influence opposite margins of the observed field. Removing either lowers the whole-Earth median integral to 577 or 573 km³, respectively. Yasuda Loc. 1 has 15 cm of preserved ash where the regional field predicts 3.64 cm. The outer contour crosses unsampled sectors, and the near-source thickness remains unresolved. [Field interpretation refits](../../comparisons/wrapped-angular-covariance/aso-occurrences/README.md)

[Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/dfcedb606663e2f961c167b5b075405484459ace/eruptions/aso-4)
