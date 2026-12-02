# Campanian Ignimbrite airfall

The VEI 7 Campanian Ignimbrite eruption at Campi Flegrei about 39,900 years ago produced both Plinian and co-ignimbrite fallout. This case combines their airborne deposits across Italy, the Mediterranean and eastern Europe. The second review accepts 194 observations at 192 positions. [Source audit](../../data/audits/Campanian-Ignimbrite/second-review/README.md) · [Reported evidence](../../data/eruptions/Campanian_Ignimbrite_second_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_second_review_fit.csv)

**The second review updates the input and observation maps only.** All model maps, integrals and scores below still use the [128-row prior input](../../data/eruptions/Campanian_Ignimbrite_fit.csv) at [revision de84842](https://github.com/siyulai21/tephra-fallout-isopachs/tree/de84842fbcd3ba473407c97f0c151c9409557097/eruptions/campanian-ignimbrite). Its SHA-256 is `81122c4ec260a3ac3f169ac02274244216416293453e079a2cc5700dcd4a488f`. No method has been refitted to this edition.

![Campanian Ignimbrite primary airfall observations](observations/overview.png)

The evidence includes ten phase-resolved deposits, a logged proximal pumice sequence at Trefola and geochemically correlated distal layers at Urluia and Kostenki. The input includes 135 point measurements, 53 minima, five local ranges and one interpreted ceiling. Black Sea core BSC_721 records a 0.1 cm visible bed. The original bulk thickness is poorly constrained to the northwest, where three German maar cores contain microscopic ash. [Numbered maps, close-ups and site index](observations/README.md) · [Locality crosswalk](../../data/audits/Campanian-Ignimbrite/second-review/localities.csv)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | whole Earth | **441** | 327–628 | 3.754 | 70.2% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/wrapped-angular-covariance/deposit.png)


## Field interpretation

San Martino and Trefola condition the near-source component within the caldera-based envelope. The plume that lofted co-ignimbrite ash also drew material from currents beyond the caldera, and distal continuation has sparse control to the west and northwest. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Source dimensions and phase assumption](../../data/audits/Campanian-Ignimbrite/wrapped-source.geojson)

![Campanian Ignimbrite proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

The geographic negative log score is 3.75 and equal-block 95% predictive coverage is 70.2%. With the eastern European group held out, only 6.5% of its point readings fall in the nominal 95% interval. Omitting the 16 compiler-only Russian Plain entries changes the independent median integral from 441 to 452 km³ and widens the integrated thickness band from 327–628 to 280–780 km³. Two source-area grid nodes required a quartile display correction, both below 0.8% in thickness. [Geographic holdouts](results/wrapped-angular-covariance/heldout.csv.gz) · [Source-reading sensitivity](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-sensitivity.json) · [Raw and displayed quartiles](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-map-quartiles.json)

The native thinning-law estimates vary strongly with distal extrapolation, particularly for the power law. The 208 km³ reported by Martí et al. is their two-phase atmospheric simulation. [Thickness–area estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Original atmospheric reconstruction](https://doi.org/10.1038/srep21220) · [Contour support](results/wrapped-angular-covariance/support.json.gz)
