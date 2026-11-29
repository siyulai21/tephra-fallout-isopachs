# Younger Toba Tuff (YTT) fallout reconstruction

The November 2026 field audit accepts **109 observations** from 257 reviewed site, sample and comparator records. The geological input contains 71 measured or reconstructed thicknesses, three preserved minima, 16 finite ranges and 19 conditional upper bounds. The fitting file uses 74 points, 16 intervals and 19 upper-censored readings. The numbered observation maps show the revised input. [Observation maps and site index](observations/README.md) · [Reported input](../../data/eruptions/YTT_second_review.csv) · [Fitting input](../../data/eruptions/YTT_second_review_minimum_fit.csv) · [Field audit](../../data/audits/YTT/second-review/README.md)

The new input includes at least 250 cm of fall at Haranggaol, new southern marine cores and site-specific archive bounds. The due-north sector still has no quantitative locality. The input audit gives the geographic effects of omitting or weakening the more conditional readings. [Field ledger](../../data/audits/YTT/second-review/sites.csv) · [Geographic coverage](../../data/audits/YTT/second-review/sensitivity-coverage.csv)

The Lake Malawi central core (T063) contributes a conditional **≤0.1 cm** limit. The calibration uses wet-weight glass counts and a measured comparison bed in the same core. [T063 counts, assumptions and weaker limits](../../data/audits/YTT/second-review/malawi-profile.md)

## Published results for the preceding 46-measurement input

All model results below were calculated on the 46-site edition. Its regional observation hull covers 17,719,965 km². The northern sector had no accepted site and contributed about 32% of the nested median-map volume in the published sector calculation. [Fitted 46-site input](../../data/eruptions/YTT_tephra.csv) · [Evidence by sector](results/nested-isopachs/footprints/sector-volumes.csv) · [Immutable result edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/49aaaa448ec2e9ab8f017873a4aba62190ce71fa/eruptions/ytt/results)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **1,079** | 799–1,460 | 1.934 | 91.3% |
| Cubic spline | observation hull | **944** | 686–1,357 | 2.153 | 82.6% |
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **1,423** | 946–2,204 | 1.515 | 93.5% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **1,227** | 980–1,524 | 1.737 | 84.8% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **1,782** | 1,124–2,994 | 1.759 | 89.1% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![YTT · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![YTT · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![YTT · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

## Inside the observation hull

![YTT · GP ensemble and cubic spline on a common scale and the full observation hull](results/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/README.md)

The published global fits used the same 46 audited rows. [What changed in the maps, volumes and validation](../../comparisons/global-extent/README.md) · [Continuation rules](../../docs/methods/finite-spread.md)

## Evidence and limitations

The fitted 46-site selection includes the two qualified Maninjau beds and core U1445B at 8 cm. The preceding audit records the source qualifications and alternative selections for those fits. The directional full fit, four buffered refits and four quadrant refits passed. The ±100 km vent window contains no fitted locality. Its core thickness and the whole-deposit estimate are conditional on the geographic model. [Contours at three scales](../../comparisons/directional/multiscale/ytt.png)

The standard local-support footprint covers 1,196,058 km². No complete isopach band passed the support and deletion checks. [Support map, partial volumes and rejected contours](results/support/README.md)

In the [earlier fitted comparison](../../archive/2026-11-22-global-extent/README.md), the corridor fit improves buffered predictions and fares worse on withheld quadrants. The full-data fit and volume population checks retained numerical warnings. [Whole-area continuation sensitivity](results/nested-whole-area/README.md)
