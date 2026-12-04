# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

The principal median map integrates to **400 km³** of bulk fallout. Nineteen additional observations constrain the revised fit, including three measured Marmara beds, two Edremit Bay cores, the Ionian Y-5 type core and a field-logged exposure on the Don. Local mismatches persist even where independent studies identify primary ash. The 12 cm Borshchevo 5 wall has a fitted latent median of 2.21 cm. [Worldwide occurrence review](../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md) · [Interpretation tests](../../comparisons/wrapped-angular-covariance/campanian-occurrences/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 220 | 142 | 55 | 12 | 11 |

The 220 observations occupy 218 positions. The reported minima enter the likelihood at the measured minimum. Upper limits and ranges retain their one- or two-sided likelihood. The ledger also preserves ash occurrences in disturbed deposits and observations without a quantitative thickness. The separate Black Sea review documents the 1 mm bed at BSC_721 and the ≤44 cm shell bracket at 24-GC3. [Reported CSV](../../data/eruptions/Campanian_Ignimbrite_occurrence_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_occurrence_review_fit.csv) · [280 locality decisions](../../data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv) · [Black Sea cores](../../data/audits/Campanian-Ignimbrite/black-sea/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **400** | 290–584 | 321–1,044 | 1.969 | 81.2% |

Geographic holdouts cover 81.2% of point readings with nominal 95% preserved-bed intervals. On the preceding 201-row input the score was 2.191 and coverage was 73.1%. The two editions use different observations and folds. Full-data sensitivity fits on the new edition put the median integral between 396 and 402 km³ across the published field interpretations. [Case summary](results/principal-volumes.csv) · [Fit and validation](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Prior 201-observation packet](results/wrapped-black-sea-201/README.md)

## Isopachs at three scales

![Principal Campanian Ignimbrite isopachs at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 218 of 220 accepted records. At the western Marmara high the 14 cm measured bed lies on a modeled median of 6.8 cm. Omitting the three independent Marmara readings moves the outer 1 cm crossing inward by 23 km on that bearing. The geometry across the western Mediterranean and wide unsampled sectors of eastern Europe depends on continuation. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and coverage](results/wrapped-angular-covariance/deposit.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Core and field sensitivities](../../comparisons/wrapped-angular-covariance/campanian-occurrences/README.md)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 400 |
| Multi-segment exponential | 345 |
| Power law | 7,483 |
| Weibull | 278 |

The three extrapolations use 11 eligible thickness ranks. On the finite Earth the principal power-law fit assigns 7,307 km³ beyond the fitted band. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fits and distal contributions](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Volume rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the four volume calculations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Previous Black Sea interpretation study](../../comparisons/wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern field bounds and tests](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Earlier northern preservation study](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Eruption catalogue](../README.md)
