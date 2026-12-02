# Laacher See airfall

The VEI 6 Laacher See eruption dispersed ash from the East Eifel across central and northern Europe about 13,000 years ago. This case combines primary fallout from the lower, middle and upper eruptive sequence. The second review accepts 149 observations and accounts for 649 evidence records. [Source audit](../../data/audits/Laacher-See/second-review/README.md) · [Reported evidence](../../data/eruptions/Laacher_See_second_review.csv) · [Fitting CSV](../../data/eruptions/Laacher_See_second_review_fit.csv)

**The second review updates the input and observation maps only.** All model maps, integrals and scores below still use the [136-row prior input](../../data/eruptions/Laacher_See_fit.csv) at [revision de84842](https://github.com/siyulai21/tephra-fallout-isopachs/tree/de84842fbcd3ba473407c97f0c151c9409557097/eruptions/laacher-see). Its SHA-256 is `e4cce6c568b83acf1a9ae65287ea97b11ee3dceddfea47ecfd158467d2eaad22`. No method has been refitted to this edition.

![Laacher See primary fall thickness observations](observations/overview.png)

The 79 measurements, 9 reported minima, 53 ranges and 8 upper limits cover all eight compass sectors. Much of the measured record lies northeast of the vent. The full site ledger preserves reworked beds and distal cryptotephra occurrences, including the geochemically correlated Nahe and Körslättamossen cores. [Numbered maps, close-ups and site index](observations/README.md) · [649 locality decisions](../../data/audits/Laacher-See/second-review/localities.csv)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | whole Earth | **19.9** | 14.1–28.7 | 1.719 | 91.3% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Laacher See (ca. 13 ka), primary airfall · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/wrapped-angular-covariance/deposit.png)


## Field interpretation

The mapped crater dimensions supply a source-area prior. Glees is the closest accepted site, 2.36 km from the reference vent, and all observations fall outside the model’s source-local partition. The western continuation and near-vent maximum therefore depend on the model. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Mapped source dimensions](../../data/audits/Laacher-See/wrapped-source.geojson)

![Laacher See proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

Equal-weight geographic holdouts give a negative log score of 1.72 and 91.3% coverage for the 95% preserved-bed interval at point observations. Removing Hämelsee raises the independent median-map integral from 19.86 to 20.77 km³. Testing the two Netzen readings gives 19.79 and 19.87 km³. The southern and southwestern thin tails and the thick near-source core have different levels of field support. [Field sensitivity results](../../comparisons/wrapped-angular-covariance/european-airfall/laacher-see-sensitivity.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Thickness–area fits](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
