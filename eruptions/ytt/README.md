# Younger Toba Tuff (YTT) fallout reconstruction

The all-bearing wrapped study evaluates this survey at proximal, intermediate and distal scales. [Three-scale comparison](../../comparisons/wrapped-angular-covariance/crosswind/maps/ytt.png) · [Fit and held-out predictions](results/wrapped-crosswind/README.md) · [Four volume estimates](results/wrapped-crosswind/volume-methods/volume-methods.csv) · [Thickness–area plot](results/wrapped-crosswind/volume-methods/thickness-area.png)

The November 2026 field audit accepts **109 observations** from 257 reviewed site, sample and comparator records. The geological input contains 71 measured or reconstructed thicknesses, three preserved minima, 16 finite ranges and 19 conditional upper bounds. The fitting file uses 74 points, 16 intervals and 19 upper-censored readings. The numbered observation maps show the revised input. [Observation maps and site index](observations/README.md) · [Reported input](../../data/eruptions/YTT_second_review.csv) · [Fitting input](../../data/eruptions/YTT_second_review_minimum_fit.csv) · [Field audit](../../data/audits/YTT/second-review/README.md)

The new input includes at least 250 cm of fall at Haranggaol, new southern marine cores and site-specific archive bounds. The due-north sector still has no quantitative locality. The input audit gives the geographic effects of omitting or weakening the more conditional readings. [Field ledger](../../data/audits/YTT/second-review/sites.csv) · [Geographic coverage](../../data/audits/YTT/second-review/sensitivity-coverage.csv)

[Revised wrapped contours at three scales](../../comparisons/wrapped-angular-covariance/source-continuation/maps/ytt.png) · [Source-continuation fit and four volume estimates](results/wrapped-source-continuation/README.md) · [Matched geographic tests](../../comparisons/wrapped-angular-covariance/source-continuation/README.md)

## Wrapped angular covariance on 109 localities

The integrated median map gives **1,630 km³**. The source-local excess contributes 4.26 km³. Using regional contours from 2 to 22.6 cm gives **1,511 km³** with the segmented exponential, **2,229 km³** with the power law and **1,558 km³** with Weibull. The central 95% interval of integrated whole-deposit draws is **1,202–6,764 km³**. No quantitative station occupies the due-north sector. The 39 inspected piston-core negatives lack a site-specific thickness threshold and remain qualitative evidence.

[Four global volume estimates](results/second-review-2026-11-28/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Thickness–√area plot](results/second-review-2026-11-28/wrapped-angular-covariance/volume-methods/thickness-area.png) · [Contour and source rules](../../docs/methods/wrapped-volume.md) · [Three-scale isopach atlas](../../comparisons/wrapped-angular-covariance/maps/nine-eruptions.pdf)

[109-site three-scale map](../../comparisons/wrapped-angular-covariance/maps/ytt-three-scales.png) · [Same windows for all four methods](../../comparisons/wrapped-angular-covariance/maps/ytt-current-controls.jpg) · [All 14 field-audit sensitivities](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-audit-sensitivity.csv) · [Numerical release](results/second-review-2026-11-28/release.json)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Wrapped angular covariance](results/second-review-2026-11-28/wrapped-angular-covariance/README.md) | whole Earth | **1,630** | 1,084–2,532 | 1.611 | 90.5% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![YTT · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/second-review-2026-11-28/wrapped-angular-covariance/deposit.png)


## Cross-checks on the 109-site input

The four models agree on a broadly northwest–southeast trend through Toba. The wrapped intermediate 8–32 cm contours turn gradually. The directional field makes a western indentation and a southern point. The spherical mixture has a pinched eastern flank at intermediate thickness, and the nested footprints extend a longer northwest axis offshore. Near the vent the wrapped 256 cm boundary has small bends that vary between two independent source fits. Haranggaol is the only local section. The full windows include every audited quantitative site. [Four-method plate](../../comparisons/wrapped-angular-covariance/maps/ytt-current-controls.jpg) · [Full-field packets and quadrature](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-controls/full-fields/) · [Source-contour crossing tests](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-source-populations.csv)

On the four matched geographic holdouts, the mean negative log scores are 1.611 for wrapped angular covariance, 1.538 for directional ensemble, 1.471 for spherical mixture, 1.559 for nested footprints. Lower scores indicate better prediction. The table retains the numerical warnings for Spherical mixture fold 2. [Scores and point coverage](../../comparisons/wrapped-angular-covariance/global-volumes/geographic-eruptions.csv) · [Native fits and held-site membership](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-controls/folds.json)

The regional GP and spline were also refit on the audited sites. Over the 25.42 million km² observation hull, their median maps integrate to 1,101 and 1,125 km³, respectively. Their equal-block geographic scores are 1.467 and 1.608. Their domains end at the survey hull. [Regional controls and data identity](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-regional-controls.csv) · [Withheld regional predictions](../../comparisons/wrapped-angular-covariance/global-volumes/ytt-regional-heldout.csv)

## Published results for the preceding 46-measurement input

The following historical comparison uses the 46-site edition. Its regional observation hull covers 17,719,965 km². The northern sector had no accepted site and contributed about 32% of the nested median-map volume in the published sector calculation. [Fitted 46-site input](../../data/eruptions/YTT_tephra.csv) · [Evidence by sector](results/nested-isopachs/footprints/sector-volumes.csv) · [Immutable result edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/49aaaa448ec2e9ab8f017873a4aba62190ce71fa/eruptions/ytt/results)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **1,079** | 799–1,460 | 1.934 | 91.3% |
| Cubic spline | observation hull | **944** | 686–1,357 | 2.153 | 82.6% |
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **1,423** | 946–2,204 | 1.515 | 93.5% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **1,227** | 980–1,524 | 1.737 | 84.8% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **1,782** | 1,124–2,994 | 1.759 | 89.1% |
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | whole Earth | **2,056** | 1,278–3,352 | 1.789 | 90.9% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![YTT · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![YTT · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![YTT · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

![YTT · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/wrapped-angular-covariance/deposit.png)

## Inside the observation hull

![YTT · GP ensemble and cubic spline on a common scale and the full observation hull](results/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/README.md)

[Previous 46-site wrapped fit at three scales](results/wrapped-angular-covariance/three-scales.png)

The published global fits used the same 46 audited rows. [What changed in the maps, volumes and validation](../../comparisons/global-extent/README.md) · [Continuation rules](../../docs/methods/finite-spread.md)

## Evidence and limitations

The fitted 46-site selection includes the two qualified Maninjau beds and core U1445B at 8 cm. The preceding audit records the source qualifications and alternative selections for those fits. The directional full fit, four buffered refits and four quadrant refits passed. The ±100 km vent window contains no fitted locality. Its core thickness and the whole-deposit estimate are conditional on the geographic model. [Contours at three scales](../../comparisons/directional/multiscale/ytt.png)

The standard local-support footprint covers 1,196,058 km². No complete isopach band passed the support and deletion checks. [Support map, partial volumes and rejected contours](results/support/README.md)

In the [earlier fitted comparison](../../archive/2026-11-22-global-extent/README.md), the corridor fit improves buffered predictions and fares worse on withheld quadrants. The full-data fit and volume population checks retained numerical warnings. [Whole-area continuation sensitivity](results/nested-whole-area/README.md)
