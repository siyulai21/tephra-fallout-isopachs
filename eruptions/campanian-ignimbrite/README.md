# Campanian Ignimbrite airfall

The VEI 7 Campanian Ignimbrite eruption at Campi Flegrei about 39,900 years ago produced both Plinian and co-ignimbrite fallout. This case combines their airborne deposits across Italy, the Mediterranean and eastern Europe. The second review accepts 194 observations at 192 positions. [Source audit](../../data/audits/Campanian-Ignimbrite/second-review/README.md) · [Reported evidence](../../data/eruptions/Campanian_Ignimbrite_second_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_second_review_fit.csv)

The audited 194-row edition now has two regional refits, a whole-Earth wrapped fit and same-edition geographic deletions for the directional, spherical-mixture and nested methods. [Matched geographic results](../../comparisons/wrapped-angular-covariance/crosswind/README.md) · [Regional fits](results/second-review-2026-12-02/README.md) · [Reported values, fitted values and held-out predictions by site](results/second-review-2026-12-02/reported-and-fitted-sites.csv)

![Campanian Ignimbrite primary airfall observations](observations/overview.png)

The evidence includes ten phase-resolved deposits, a logged proximal pumice sequence at Trefola and geochemically correlated distal layers at Urluia and Kostenki. The input includes 135 point measurements, 53 minima, five local ranges and one interpreted ceiling. Black Sea core BSC_721 records a 0.1 cm visible bed. The original bulk thickness is poorly constrained to the northwest, where three German maar cores contain microscopic ash. [Numbered maps, close-ups and site index](observations/README.md) · [Locality crosswalk](../../data/audits/Campanian-Ignimbrite/second-review/localities.csv)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **222** | 175–282 | 2.122 | 86.7% |
| Cubic spline | observation hull | **260** | 233–290 | 2.076 | 91.5% |
| [Wrapped angular covariance](results/second-review-2026-12-02/wrapped-angular-covariance/README.md) | whole Earth | **473** | 323–743 | 2.316 | 78.7% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/second-review-2026-12-02/wrapped-angular-covariance/deposit.png)

## Inside the observation hull

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · GP ensemble and cubic spline on a common scale and the full observation hull](results/second-review-2026-12-02/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/second-review-2026-12-02/README.md)

## Field constraints and distal volume

4 sections constrain a local excess inside the caldera neighborhood. The regional fit uses the other 190 rows. Black Sea core BSC_721 records a 0.1 cm visible bed. The fitted preserved-bed median is 0.51 cm. With the core withheld it is 3.76 cm, and the probability of a bed below 0.1 cm is 0.0068%. The model overpredicts deposition there. The power law assigns 22,264 km³ beyond its outer fitted contour. Its very slow decay makes the volume sensitive to the final cutoff. [Omission predictions](../../comparisons/wrapped-angular-covariance/crosswind/campanian-ignimbrite-audit-deletions.csv) · [Contour support](results/second-review-2026-12-02/wrapped-angular-covariance/support.json.gz)

[Three-scale comparison](../../comparisons/wrapped-angular-covariance/crosswind/maps/campanian-ignimbrite.png) · [Fit and held-out predictions](results/second-review-2026-12-02/wrapped-angular-covariance/README.md) · [Four volume estimates](results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Thickness–area plot](results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Earlier 128-row fit

These results describe the preceding fitting edition in [revision acb0d3c](https://github.com/siyulai21/tephra-fallout-isopachs/tree/acb0d3c169660d750a4da2ca7690778bbdd26b75/eruptions/campanian-ignimbrite).

San Martino and Trefola condition the near-source component within the caldera-based envelope. The plume that lofted co-ignimbrite ash also drew material from currents beyond the caldera, and distal continuation has sparse control to the west and northwest. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Source dimensions and phase assumption](../../data/audits/Campanian-Ignimbrite/wrapped-source.geojson)

![Campanian Ignimbrite proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

The geographic negative log score is 3.75 and equal-block 95% predictive coverage is 70.2%. With the eastern European group held out, only 6.5% of its point readings fall in the nominal 95% interval. Omitting the 16 compiler-only Russian Plain entries changes the independent median integral from 441 to 452 km³ and widens the integrated thickness band from 327–628 to 280–780 km³. Two source-area grid nodes required a quartile display correction, both below 0.8% in thickness. [Geographic holdouts](results/wrapped-angular-covariance/heldout.csv.gz) · [Source-reading sensitivity](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-sensitivity.json) · [Raw and displayed quartiles](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-map-quartiles.json)

The native thinning-law estimates vary strongly with distal extrapolation, particularly for the power law. The 208 km³ reported by Martí et al. is their two-phase atmospheric simulation. [Thickness–area estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Original atmospheric reconstruction](https://doi.org/10.1038/srep21220) · [Contour support](results/wrapped-angular-covariance/support.json.gz)
