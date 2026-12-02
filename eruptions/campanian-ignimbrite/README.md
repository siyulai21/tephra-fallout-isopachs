# Campanian Ignimbrite airfall

The VEI 7 Campanian Ignimbrite eruption at Campi Flegrei about 39,900 years ago produced both Plinian and co-ignimbrite fallout. This case combines their airborne deposits across Italy, the Mediterranean and eastern Europe. The 128 accepted observations occupy 125 distinct published positions. [Source audit](../../data/audits/Campanian-Ignimbrite/README.md) · [Reported evidence](../../data/eruptions/Campanian_Ignimbrite.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_fit.csv)

![Campanian Ignimbrite primary airfall observations](observations/overview.png)

The evidence includes ten phase-resolved deposits, a logged proximal pumice sequence at Trefola and geochemically correlated distal layers at Urluia and Kostenki. Three proximal readings preserve only part of the airborne sequence. The original bulk thickness is poorly constrained to the northwest, where three German maar cores contain microscopic ash. [Numbered maps, close-ups and site index](observations/README.md) · [Locality crosswalk](../../data/audits/Campanian-Ignimbrite/localities.csv)

## Wrapped angular covariance

The whole-Earth median-thickness map integrates to **441 km³** of bulk airfall. Integrating its pointwise 25th and 75th thickness percentiles gives **327–628 km³**. San Martino and Trefola condition the near-source component within the caldera-based envelope. The plume that lofted co-ignimbrite ash also drew material from currents beyond the caldera, and distal continuation has sparse control to the west and northwest. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Source dimensions and phase assumption](../../data/audits/Campanian-Ignimbrite/wrapped-source.geojson)

![Campanian Ignimbrite proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

The geographic negative log score is 3.75 and equal-block 95% predictive coverage is 70.2%. With the eastern European group held out, only 6.5% of its point readings fall in the nominal 95% interval. Omitting the 16 compiler-only Russian Plain entries changes the independent median integral from 441 to 452 km³ and widens the integrated thickness band from 327–628 to 280–780 km³. Two source-area grid nodes required a quartile display correction, both below 0.8% in thickness. [Geographic holdouts](results/wrapped-angular-covariance/heldout.csv.gz) · [Source-reading sensitivity](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-sensitivity.json) · [Raw and displayed quartiles](../../comparisons/wrapped-angular-covariance/european-airfall/campanian-ignimbrite-map-quartiles.json)

The native thinning-law estimates vary strongly with distal extrapolation, particularly for the power law. The 208 km³ reported by Martí et al. is their two-phase atmospheric simulation. [Thickness–area estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Original atmospheric reconstruction](https://doi.org/10.1038/srep21220) · [Contour support](results/wrapped-angular-covariance/support.json.gz)
