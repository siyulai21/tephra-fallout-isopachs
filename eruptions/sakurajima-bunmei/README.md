# Sakurajima Bunmei (1471–1476), P3 airfall

The VEI 4 Bunmei eruption opened flank vents on Sakurajima. The P3 pumice-fall sections extend northeast onto Kyushu. The 113 observations include 104 measurements, one reported minimum, five ranges and three upper limits. The incomplete 250 cm section enters at its reported minimum. Northern proximal deposits locally include density-current interbeds, and the northern Kagoshima Bay core supplies a single 8 cm marine thickness. The directional estimate is 0.821 km³. Omitting the marine core gives 0.832 km³, while omitting mapped northern-ridge literature stations gives 1.045 km³. [Source audit](../../data/audits/Sakurajima-historical/README.md) · [Observation atlas](observations/README.md) · [Registered fitting data](../../data/eruptions/Sakurajima_Bunmei_fit.csv)

Nishihara et al. report 0.53 km³ from the mapped pumice isopachs. That published comparison uses a different spatial reconstruction. [Field study, Table 3](https://doi.org/10.3389/feart.2022.988373)

The nested footprint gives a median-map integral of 0.645 km³. The four buffered geographic fits passed. Independent posterior populations still disagreed on local thickness in the full-data fit after all four sampling attempts. The selected field and its numerical warnings are retained. [Nested footprint diagnostics](results/nested-isopachs/footprints/report.json)

The spherical mixture gives 0.589 km³. The baseline sampler passed. Independent subsets of its draws disagreed on the whole-deposit volume. Three of the seven alternative priors also retained numerical warnings. All four geographic holdouts passed. [Spherical fit diagnostics](results/spherical-mixture/report.json) · [Eight prior assumptions](results/spherical-mixture/extent/prior-sensitivity.json)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **0.367** | 0.252–0.539 | 3.690 | 74.3% |
| Cubic spline | observation hull | **0.319** | 0.239–0.522 | 5.151 | 67.6% |
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **0.821** | 0.446–1.97 | 1.368 | 94.3% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **0.589** | 0.418–1.51 † | 1.792 | 82.9% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **0.645** | 0.482–0.928 † | 1.505 | 87.6% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Sakurajima Bunmei (1471–1476), P3 airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![Sakurajima Bunmei (1471–1476), P3 airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![Sakurajima Bunmei (1471–1476), P3 airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

## Inside the observation hull

![Sakurajima Bunmei (1471–1476), P3 airfall · GP ensemble and cubic spline on a common scale and the full observation hull](results/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/README.md)

[Directional predictions at the inspected archives](results/directional/bearing/inspected-archive-predictions.json) · [Fixed-direction control](results/directional/ensemble/README.md) · [Single-structure control](results/directional/single-structure/README.md) · [Whole-area nested control](results/nested-whole-area/README.md)

[Regional support and deletion checks](results/support/README.md) · [Machine-readable volumes](results/principal-volumes.csv) · [Site-by-site geographic predictions](results/geographic-site-validation.csv) · [Sampling diagnostics](results/sampling/attempts.csv) · [Native workflow runs and file identities](results/workflow-provenance.json)
