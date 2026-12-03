# Minoan

The all-bearing wrapped study evaluates this survey at proximal, intermediate and distal scales. [Three-scale comparison](../../comparisons/wrapped-angular-covariance/crosswind/maps/minoan.png) · [Fit and held-out predictions](results/wrapped-crosswind/README.md) · [Four volume estimates](results/wrapped-crosswind/volume-methods/volume-methods.csv) · [Thickness–area plot](results/wrapped-crosswind/volume-methods/thickness-area.png)

[Principal input maps and numbered detail plates](observations/README.md)

The five reconstructions use the same 101 accepted fallout localities. Field reports give 92 measured thicknesses, 9 lower limits, 0 upper limits and 0 two-sided ranges. Each lower limit enters the fit as a point at its reported value, including the 4 beyond 25 km. Upper limits and ranges retain their respective one-sided and two-sided probabilities. [Source audit](../../data/audits/Minoan/README.md) · [Reported table](../../data/eruptions/Minoan_tephra.csv) · [Fitting table](../../data/eruptions/Minoan_tephra_minimum_fit.csv)

The site table pairs each source classification with its fitting value, geographic fold, mapped thickness and held-out score. It includes the predictive median or cumulative probability at the site value where the method saves it. A fitted minimum can underestimate total fallout at an incomplete section. [Reported and fitted sites](results/minimum-fit-2026-11-25/reported-and-fitted-sites.csv) · [Changes by method and coverage by source type](results/minimum-fit-2026-11-25/minimum-fit-comparison.csv) · [Fitting convention](../../docs/methods/reported-minimum-fitting.md)

[Four global volume estimates](results/minimum-fit-2026-11-25/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Thickness–√area plot](results/minimum-fit-2026-11-25/wrapped-angular-covariance/volume-methods/thickness-area.png) · [Contour and source rules](../../docs/methods/wrapped-volume.md) · [Three-scale isopach atlas](../../comparisons/wrapped-angular-covariance/maps/nine-eruptions.pdf)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **20.4** | 12.6–34.3 | 1.542 | 97.0% |
| Cubic spline | observation hull | **24.1** | 23.1–25.1 | 1.928 | 92.1% |
| [Multiscale directional ensemble](results/minimum-fit-2026-11-25/directional/README.md) | whole Earth | **33.2** | 20.9–60.9 | 1.597 | 95.0% |
| [Spherical mixture](results/minimum-fit-2026-11-25/spherical-mixture/README.md) | whole Earth | **26.5** | 20.2–38.5 | 1.594 | 95.0% |
| [Bayesian nested footprints](results/minimum-fit-2026-11-25/nested-isopachs/README.md) | whole Earth | **60.9** | 34.6–116 | 1.675 | 90.1% |
| [Wrapped angular covariance](results/minimum-fit-2026-11-25/wrapped-angular-covariance/README.md) | whole Earth | **29.2** | 22.2–39.7 | 1.525 | 94.0% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Minoan · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/minimum-fit-2026-11-25/directional/deposit.png)

![Minoan · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/minimum-fit-2026-11-25/spherical-mixture/deposit.png)

![Minoan · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/minimum-fit-2026-11-25/nested-isopachs/deposit.png)

![Minoan · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/minimum-fit-2026-11-25/wrapped-angular-covariance/deposit.png)

## Inside the observation hull

![Minoan · GP ensemble and cubic spline on a common scale and the full observation hull](results/minimum-fit-2026-11-25/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/minimum-fit-2026-11-25/README.md)

[Wrapped angular covariance at three scales](results/minimum-fit-2026-11-25/wrapped-angular-covariance/three-scales.png) · [Geological review and matched validation](../../comparisons/wrapped-angular-covariance/evidence.md)

## Nested geometry and field agreement

The 16 cm contour now tilts southeast near the vent before the lower contours turn toward an approximately eastward distal axis. The joint geometry remains connected, with orderly widening and no artificial lobe junction. The proximal contour is visibly part of that turning field in the full map. North–south spreading contracts, but the eastward 1 cm continuation becomes longer and the westward thin contours also extend. These unsampled margins remain conditional; this case does not demonstrate a universal reduction in upwind reach.

The 2 cm northern locality at row 63 and the 0.2 cm southeastern locality at row 94 improve. Conversely, the 1 cm western observation at row 5 (104 km) is overpredicted more strongly, while the nearby 10 cm western observation at row 4 (82 km) improves. The field still misses that sharp local thickness contrast. Measured log RMSE changes from 0.989 to 0.984, median absolute log error worsens from 0.519 to 0.531, and geographic score improves from 1.711 to 1.675. The observations contain no upper limits or intervals.

[Three-scale comparison, site identities and contour diagnostics](../../comparisons/nested-isopachs/adaptive-growth/visual-review.md#minoan)

## Evidence and checks

[Matched predictions by locality](results/minimum-fit-2026-11-25/geographic-site-validation.csv) · [Sampling attempts and diagnostics](results/minimum-fit-2026-11-25/sampling/attempts.csv) · [Numerical checks and file identities](results/minimum-fit-2026-11-25/release.json) · [Spherical fits and computing revisions](results/minimum-fit-2026-11-25/spherical-mixture/workflow-provenance.json) · [Regional support](results/minimum-fit-2026-11-25/support/README.md) · [Whole-area sensitivity](results/minimum-fit-2026-11-25/nested-whole-area/README.md)

[Previous maps and geological assessment](previous-minimum-treatment.md) · [Change at all distances across eruptions](../../comparisons/reported-minima/README.md)
