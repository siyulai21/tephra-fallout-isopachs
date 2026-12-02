# Laacher See airfall

The VEI 6 Laacher See eruption dispersed ash from the East Eifel across central and northern Europe about 13,000 years ago. This case combines primary fallout from the lower, middle and upper eruptive sequence. The second review accepts 149 observations and accounts for 649 evidence records. [Source audit](../../data/audits/Laacher-See/second-review/README.md) · [Reported evidence](../../data/eruptions/Laacher_See_second_review.csv) · [Fitting CSV](../../data/eruptions/Laacher_See_second_review_fit.csv)

**The second review updates the input and observation maps only.** All model maps, integrals and scores below still use the [136-row prior input](../../data/eruptions/Laacher_See_fit.csv) at [revision de84842](https://github.com/siyulai21/tephra-fallout-isopachs/tree/de84842fbcd3ba473407c97f0c151c9409557097/eruptions/laacher-see). Its SHA-256 is `e4cce6c568b83acf1a9ae65287ea97b11ee3dceddfea47ecfd158467d2eaad22`. No method has been refitted to this edition.

![Laacher See primary fall thickness observations](observations/overview.png)

The 79 measurements, 9 reported minima, 53 ranges and 8 upper limits cover all eight compass sectors. Much of the measured record lies northeast of the vent. The full site ledger preserves reworked beds and distal cryptotephra occurrences, including the geochemically correlated Nahe and Körslättamossen cores. [Numbered maps, close-ups and site index](observations/README.md) · [649 locality decisions](../../data/audits/Laacher-See/second-review/localities.csv)

The wrapped angular covariance fit is under separate model review. [Wrapped results in draft PR #77](https://github.com/siyulai21/tephra-fallout-isopachs/pull/77) · [Candidate model](https://github.com/siyulai21/tephra-fallout-isopachs/pull/69)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **22.3** | 15.9–31.3 | 1.733 | 96.5% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **27.8** | 18.7–42.1 | 1.864 | 94.2% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **73.9** | 43.9–169 | 2.201 | 83.7% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Laacher See (ca. 13 ka), primary airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![Laacher See (ca. 13 ka), primary airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![Laacher See (ca. 13 ka), primary airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

## Contour support and validation

All three contour-support policies rejected a complete supported band for each model. The whole-Earth volumes depend on the fitted continuation.

At the 1 cm display floor, the directional, spherical-mixture and nested footprint contours enclose 67, 66 and 62 of the 136 fitted locations, respectively. The nested footprint model covered 17 of 28 point readings in its weakest geographic holdout. The spherical baseline passed its sampling checks. The diffuse-tail and Gaussian-error prior fits retained warnings. The nested whole-area sensitivity integrates to 53.9 km³ and retains numerical warnings in the full fit and all four holdouts.

Reported minima count as point measurements in the geographic coverage calculation.

[Volume table](results/principal-volumes.csv) · [Geographic validation by observation](results/geographic-site-validation.csv) · [Sampling attempts](results/sampling/attempts.csv) · [Fit provenance](results/workflow-provenance.json)

[Directional fixed-direction control](results/directional/ensemble/README.md) · [Directional single-structure reference](results/directional/single-structure/README.md) · [Spherical continuation sensitivities](results/spherical-mixture/sensitivity-study/README.md) · [Nested whole-area sensitivity](results/nested-whole-area/README.md)

[Directional archive predictions](results/directional/bearing/inspected-archive-predictions.json) · [Spherical archive predictions](results/spherical-mixture/archive-evidence/README.md) · [Nested archive predictions](results/nested-isopachs/footprints/archive-probes.json)
