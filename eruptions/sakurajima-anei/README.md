# Sakurajima An-ei (1779–1782), P2 airfall

The VEI 4 eruption began on 8 November 1779. Pumice-fall sections near Sakurajima define an easterly lobe. Five contemporary ash depths extend the quantitative field from Shikoku to central Honshu, including 0.4 mm at Akechi and about 6 mm at Tatsunokuchi. The input combines 72 point thicknesses and two local ranges. A 4 cm marine horizon has a less secure age assignment. The directional median-map integral is 17.5 km³ with the historical depths. Omitting those ten readings gives 0.182 km³. Treating them as upper limits gives 0.177 km³. [Source audit](../../data/audits/Sakurajima-historical/README.md) · [Observation atlas](observations/README.md) · [Registered fitting data](../../data/eruptions/Sakurajima_Anei.csv)

Nishihara et al. report 0.22 km³ from the mapped pumice isopachs. That published comparison uses a different spatial reconstruction. [Field study, Table 3](https://doi.org/10.3389/feart.2022.988373)

The nested footprint gives a median-map integral of 6.50 km³. Its full fit and four geographic deletions passed. One geographic deletion in the regional spline sensitivity produced an expected volume beyond numerical range. Its median-map estimate and logarithmic integral remain available. [Nested footprint diagnostics](results/nested-isopachs/footprints/report.json) · [Regional support checks](results/support/README.md)

The spherical mixture gives 7.13 km³. Its baseline and all four geographic holdouts passed. Under the one-fan and diffuse-mixture-weight priors, independent subsets of the draws disagreed on the whole-deposit volume. The diffuse-mixture-weight sampler also retained a convergence warning. [Spherical fit diagnostics](results/spherical-mixture/report.json) · [Eight prior assumptions](results/spherical-mixture/extent/prior-sensitivity.json)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **0.228** | 0.137–0.401 | 4.675 | 94.4% |
| Cubic spline | observation hull | **0.54** | 0.303–1.06 | 2.571 | 79.2% |
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **17.5** | 5.72–49.7 | 1.843 | 90.3% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **7.13** | 3.08–23.7 | 2.330 | 88.9% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **6.5** | 4.21–11 | 1.837 | 87.5% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Sakurajima An-ei (1779–1782), P2 airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![Sakurajima An-ei (1779–1782), P2 airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![Sakurajima An-ei (1779–1782), P2 airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

## Inside the observation hull

![Sakurajima An-ei (1779–1782), P2 airfall · GP ensemble and cubic spline on a common scale and the full observation hull](results/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/README.md)

[Directional predictions at the inspected archives](results/directional/bearing/inspected-archive-predictions.json) · [Fixed-direction control](results/directional/ensemble/README.md) · [Single-structure control](results/directional/single-structure/README.md) · [Whole-area nested control](results/nested-whole-area/README.md)

[Regional support and deletion checks](results/support/README.md) · [Machine-readable volumes](results/principal-volumes.csv) · [Site-by-site geographic predictions](results/geographic-site-validation.csv) · [Sampling diagnostics](results/sampling/attempts.csv) · [Native workflow runs and file identities](results/workflow-provenance.json)
