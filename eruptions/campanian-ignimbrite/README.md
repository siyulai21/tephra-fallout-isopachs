# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

The principal map integrates to **404 km³**. In the southeastern Black Sea it predicts **2.77 cm** at the measured **0.1 cm** BSC_721 bed. Including a newly bounded second core changes the 1 cm crossing by 0.3 km on that bearing. Omitting both Black Sea cores extends it by 454 km. [Black Sea fits and held-out predictions](../../comparisons/wrapped-angular-covariance/campanian-black-sea/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 201 | 135 | 53 | 6 | 7 |

The 201 observations occupy 199 positions. At 24-GC3, a glass-correlated visible bed near the core end falls between two shell sampling depths. The **≤44 cm** ceiling assumes an intact local bracket. At 25-GC1, the 1 mm bed sits inside a 7 cm interval of redistributed shards. The 53 reported minima enter as point measurements and all seven ranges retain their two endpoints. [Reported CSV](../../data/eruptions/Campanian_Ignimbrite_black_sea.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_black_sea_fit.csv) · [Black Sea field and profile audit](../../data/audits/Campanian-Ignimbrite/black-sea/README.md) · [Observation maps and site index](observations/README.md)

Adriatic and lower Danube constraints include ≤10 cm at PRAD1-2, 7–32 cm at SA03-03, 20–60 cm at Căciulătești and ceilings of 75 cm at Drăgănești-Olt, 10 cm at Lunca and 4 cm at Balta Albă Kurgan. [Northern field evidence](../../data/audits/Campanian-Ignimbrite/northern-bounds/README.md) · [Northern-sector interpretation tests on 200 observations](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **404** | 289–597 | 323–1,135 | 2.191 | 73.1% |

Geographic holdouts cover 73.1% of point readings with nominal 95% observation intervals. With the Black Sea region withheld, the local preserved-bed median is 0.32 cm at BSC_721. On the same four geographic folds, omitting both Black Sea observations from training reduces point coverage to 70.5%. [Case summary](results/principal-volumes.csv) · [Geographic, quadrant and distal validation](results/wrapped-angular-covariance/report.json) · [Native held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-interpretation comparisons](../../comparisons/wrapped-angular-covariance/campanian-black-sea/README.md)

## Isopachs at three scales

![Principal Campanian Ignimbrite isopachs at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 199 of 201 accepted records. The proximal loops close around the caldera, and the intermediate northern contours curve across the Adriatic. The distal fan reaches the Russian stations. The Black Sea investigations cluster on the southeastern ridge. The western basin and much of northern Europe remain sparsely constrained. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and coverage record](results/wrapped-angular-covariance/deposit.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 404 |
| Multi-segment exponential | 332 |
| Power law | 8,713 |
| Weibull | 261 |

The three fitted laws use 9 eligible thickness ranks and the published source-local contribution. The finite-Earth power-law fit places 8,569 km³ beyond the fitted band and diverges on the infinite plane. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fits and distal contributions](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Volume rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the four volume calculations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Preceding 200-reading fit](results/wrapped-northern-bounds-200/README.md) · [195-reading fit](results/wrapped-northern-flank-195/README.md) · [195-reading preservation study](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Two-reach sensitivity on 194 readings](results/wrapped-two-reach/README.md) · [Eruption catalogue](../README.md)
