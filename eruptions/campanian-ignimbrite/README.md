# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

The principal map integrates to **404 km³**. Revised Adriatic and Romanian field bounds move the 1 cm crossing due north from 1,237 to **1,017 km**. Its northeast crossing remains near 2,896 km. The northern flank depends strongly on how much original fallout the marine cores retained. [Omission, recovery and visibility comparisons](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 200 | 135 | 53 | 5 | 7 |

The 200 observations occupy 198 positions. Clear-shard counts and visible reference beds support a conditional ≤10 cm at PRAD1-2 and 7–32 cm at SA03-03. Four lower Danube records add a 20–60 cm interval at Căciulătești and ceilings of 75 cm at Drăgănești-Olt, 10 cm at Lunca and 4 cm at Balta Albă Kurgan. The 53 reported minima enter as point observations. The seven intervals retain both endpoints. [Reported CSV](../../data/eruptions/Campanian_Ignimbrite_northern_bounds.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_northern_bounds_fit.csv) · [Field evidence, counts and primary sources](../../data/audits/Campanian-Ignimbrite/northern-bounds/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **404** | 289–598 | 310–1,008 | 2.351 | 66.8% |

Geographic holdouts cover 66.8% of point readings with nominal 95% observation intervals. Training on the preceding observations gives 68.0% on the same held-out events. The median at Căciulătești falls below the 20 cm floor, and at Balta Albă Kurgan it exceeds the 4 cm ceiling. These opposing local discrepancies remain in the assessment. [Case summary](results/principal-volumes.csv) · [Geographic, quadrant and distal validation](results/wrapped-angular-covariance/report.json) · [Native held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Matched forecasts](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/geographic.csv)

## Isopachs at three scales

![Principal Campanian Ignimbrite isopachs at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 198 of 200 accepted records. The proximal loops close around the caldera, and the intermediate northern contours curve across the Adriatic. The distal fan reaches the Russian stations. The central Baltic reference location (56° N, 18° E) has median 0.65 cm and conditional latent 95% interval 0.03–5.95 cm. Northern Europe beyond the inspected archives remains sparsely constrained. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and coverage record](results/wrapped-angular-covariance/deposit.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 404 |
| Multi-segment exponential | 332 |
| Power law | 8,715 |
| Weibull | 261 |

The three fitted laws use 9 eligible thickness ranks and the published source-local contribution. The finite-Earth power-law fit places 8,570 km³ beyond the fitted band and diverges on the infinite plane. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fits and distal contributions](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Volume rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the four volume calculations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [195-reading fit](results/wrapped-northern-flank-195/README.md) · [195-reading preservation study](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Two-reach sensitivity on 194 readings](results/wrapped-two-reach/README.md) · [Eruption catalogue](../README.md)
