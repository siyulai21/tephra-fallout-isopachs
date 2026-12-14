# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

Nineteen observations added in the worldwide review constrain the fit, including three measured Marmara beds, two Edremit Bay cores, the Ionian Y-5 type core and a field-logged exposure on the Don. Local mismatches persist even where independent studies identify primary ash. The 12 cm Borshchevo 5 wall has a fitted latent median of 2.17 cm. [Worldwide occurrence review](../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md) · [Interpretation tests](../../comparisons/wrapped-angular-covariance/campanian-occurrences/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 220 | 142 | 55 | 12 | 11 |

The 220 observations occupy 218 positions. The reported minima enter the likelihood at the measured minimum. Upper limits and ranges retain their one- or two-sided likelihood. The ledger also preserves ash occurrences in disturbed deposits and observations without a quantitative thickness. The separate Black Sea review documents the 1 mm bed at BSC_721 and the ≤44 cm shell bracket at 24-GC3. [Reported CSV](../../data/inputs/campanian-ignimbrite-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv) · [280 locality decisions](../../data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv) · [Black Sea cores](../../data/audits/Campanian-Ignimbrite/black-sea/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **386** | 276–574 | 319–1,080 | 2.237 | 72.5% |

In the weakest geographic holdout, the nominal 95% preserved-bed intervals cover 45.5% of point readings. Across the current field-interpretation fits the median integral spans 382–388 km³. The preceding 201-record source-separated study scored 2.191 with 73.1% point coverage on its own geographic folds. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Prior 201-observation packet](results/wrapped-black-sea-201/README.md)

## Isopachs at three scales

![Principal Campanian Ignimbrite isopachs at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 2 cm outer isopach encloses 201 of 220 modeled records. The 512 cm innermost level encloses the vent and 2 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 386 |
| Multi-segment exponential | 334 |
| Power law | 2,786 |
| Weibull | 2,786 |

The three continuations use 29 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 2,590 km³ beyond the outer anchor. Its infinite-plane tail diverges. The data leave the Weibull scale unidentified. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the four volume calculations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Previous Black Sea interpretation study](../../comparisons/wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern field bounds and tests](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Earlier northern preservation study](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Eruption catalogue](../README.md)
