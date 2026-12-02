# Campanian Ignimbrite airfall

The VEI 7 Campanian Ignimbrite eruption at Campi Flegrei about 39,900 years ago produced both Plinian and co-ignimbrite fallout. This case combines their airborne deposits across Italy, the Mediterranean and eastern Europe. The second review accepts 194 observations at 192 positions. [Source audit](../../data/audits/Campanian-Ignimbrite/second-review/README.md) · [Reported evidence](../../data/eruptions/Campanian_Ignimbrite_second_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_second_review_fit.csv)

**The second review updates the input and observation maps only.** All model maps, integrals and scores below still use the [128-row prior input](../../data/eruptions/Campanian_Ignimbrite_fit.csv) at [revision de84842](https://github.com/siyulai21/tephra-fallout-isopachs/tree/de84842fbcd3ba473407c97f0c151c9409557097/eruptions/campanian-ignimbrite). Its SHA-256 is `81122c4ec260a3ac3f169ac02274244216416293453e079a2cc5700dcd4a488f`. No method has been refitted to this edition.

![Campanian Ignimbrite primary airfall observations](observations/overview.png)

The evidence includes ten phase-resolved deposits, a logged proximal pumice sequence at Trefola and geochemically correlated distal layers at Urluia and Kostenki. The input includes 135 point measurements, 53 minima, five local ranges and one interpreted ceiling. Black Sea core BSC_721 records a 0.1 cm visible bed. The original bulk thickness is poorly constrained to the northwest, where three German maar cores contain microscopic ash. [Numbered maps, close-ups and site index](observations/README.md) · [Locality crosswalk](../../data/audits/Campanian-Ignimbrite/second-review/localities.csv)

The wrapped angular covariance fit is under separate model review. [Wrapped results in draft PR #77](https://github.com/siyulai21/tephra-fallout-isopachs/pull/77) · [Candidate model](https://github.com/siyulai21/tephra-fallout-isopachs/pull/69)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Multiscale directional ensemble](results/directional/README.md) | whole Earth | **544** | 353–929 | 1.959 | 92.1% |
| [Spherical mixture](results/spherical-mixture/README.md) | whole Earth | **674** | 385–1,313 † | 2.130 † | 82.7% |
| [Bayesian nested footprints](results/nested-isopachs/README.md) | whole Earth | **1,075** | 646–2,058 | 2.731 | 73.2% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Multiscale directional ensemble. Full deposit, near-vent detail and thickness versus square root of area.](results/directional/deposit.png)

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Spherical mixture. Full deposit, near-vent detail and thickness versus square root of area.](results/spherical-mixture/deposit.png)

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Bayesian nested footprints. Full deposit, near-vent detail and thickness versus square root of area.](results/nested-isopachs/deposit.png)

## Contour support and validation

All three contour-support policies rejected a complete supported band for each model. The whole-Earth volumes depend on the fitted continuation.

The spherical fit retained chain-mixing warnings after three full-data attempts, with a maximum split R-hat of 1.137 and a minimum bulk effective sample size of 20. Two of its four geographic holdouts retained sampling warnings. The nested footprint fit covered 5 of 31 point readings in its weakest holdout. Its 1 cm contour extends thousands of kilometres beyond the sampled sites. The nested whole-area sensitivity integrates to 509 km³ and retains warnings in two geographic holdouts.

Reported minima count as point measurements in the geographic coverage calculation.

[Volume table](results/principal-volumes.csv) · [Geographic validation by observation](results/geographic-site-validation.csv) · [Sampling attempts](results/sampling/attempts.csv) · [Fit provenance](results/workflow-provenance.json)

[Directional fixed-direction control](results/directional/ensemble/README.md) · [Directional single-structure reference](results/directional/single-structure/README.md) · [Spherical continuation sensitivities](results/spherical-mixture/sensitivity-study/README.md) · [Nested whole-area sensitivity](results/nested-whole-area/README.md)

[Directional archive predictions](results/directional/bearing/inspected-archive-predictions.json) · [Spherical archive predictions](results/spherical-mixture/archive-evidence/README.md) · [Nested archive predictions](results/nested-isopachs/footprints/archive-probes.json)
