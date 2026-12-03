# Laacher See airfall

The VEI 6 Laacher See eruption dispersed ash from the East Eifel across central and northern Europe about 13,000 years ago. This case combines primary fallout from the lower, middle and upper eruptive sequence. The second review accepts 149 observations and accounts for 649 evidence records. [Source audit](../../data/audits/Laacher-See/second-review/README.md) · [Reported evidence](../../data/eruptions/Laacher_See_second_review.csv) · [Fitting CSV](../../data/eruptions/Laacher_See_second_review_fit.csv)

The audited 149-row edition now has two regional refits, a whole-Earth wrapped fit and same-edition geographic deletions for the directional, spherical-mixture and nested methods. [Matched geographic results](../../comparisons/wrapped-angular-covariance/crosswind/README.md) · [Regional fits](results/second-review-2026-12-02/README.md) · [Reported values, fitted values and held-out predictions by site](results/second-review-2026-12-02/reported-and-fitted-sites.csv)

![Laacher See primary fall thickness observations](observations/overview.png)

The 79 measurements, 9 reported minima, 53 ranges and 8 upper limits cover all eight compass sectors. Much of the measured record lies northeast of the vent. The full site ledger preserves reworked beds and distal cryptotephra occurrences, including the geochemically correlated Nahe and Körslättamossen cores. [Numbered maps, close-ups and site index](observations/README.md) · [649 locality decisions](../../data/audits/Laacher-See/second-review/localities.csv)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| GP ensemble | observation hull | **20** | 15.2–26.3 | 7.832 | 67.0% |
| Cubic spline | observation hull | **22.6** | 18.8–27.3 | 3.544 | 59.1% |
| [Wrapped angular covariance](results/second-review-2026-12-02/wrapped-angular-covariance/README.md) | whole Earth | **18.8** | 13.4–27.1 | 1.616 | 97.6% |

Lower scores indicate better geographic prediction. Coverage counts held-out measurements and reported minima fitted as points. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Laacher See (ca. 13 ka), primary airfall · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/second-review-2026-12-02/wrapped-angular-covariance/deposit.png)

## Inside the observation hull

![Laacher See (ca. 13 ka), primary airfall · GP ensemble and cubic spline on a common scale and the full observation hull](results/second-review-2026-12-02/isopachs.png)

The GP and spline integrate over the dashed hull. Gaps inside it can still be poorly constrained. [Regional fits and numerical checks](results/second-review-2026-12-02/README.md)

## Field constraints and distal volume

No section falls inside the mapped source-local neighborhood. With the Plansee 0.8 cm ceiling withheld, the preserved-bed median there is 0.165 cm. The probability below the ceiling is 95.4%, falling to 91.0% when all five interpreted ceilings are withheld. The southern extent depends on preservation and visibility at the actual archive sites. [Omission predictions](../../comparisons/wrapped-angular-covariance/crosswind/laacher-see-audit-deletions.csv) · [Contour support](results/second-review-2026-12-02/wrapped-angular-covariance/support.json.gz)

[Three-scale comparison](../../comparisons/wrapped-angular-covariance/crosswind/maps/laacher-see.png) · [Fit and held-out predictions](results/second-review-2026-12-02/wrapped-angular-covariance/README.md) · [Four volume estimates](results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Thickness–area plot](results/second-review-2026-12-02/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Earlier 136-row fit

These results describe the preceding fitting edition in [revision acb0d3c](https://github.com/siyulai21/tephra-fallout-isopachs/tree/acb0d3c169660d750a4da2ca7690778bbdd26b75/eruptions/laacher-see).

The mapped crater dimensions supply a source-area prior. Glees is the closest accepted site, 2.36 km from the reference vent, and all observations fall outside the model’s source-local partition. The western continuation and near-vent maximum therefore depend on the model. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Mapped source dimensions](../../data/audits/Laacher-See/wrapped-source.geojson)

![Laacher See proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

Equal-weight geographic holdouts give a negative log score of 1.72 and 91.3% coverage for the 95% preserved-bed interval at point observations. Removing Hämelsee raises the independent median-map integral from 19.86 to 20.77 km³. Testing the two Netzen readings gives 19.79 and 19.87 km³. The southern and southwestern thin tails and the thick near-source core have different levels of field support. [Field sensitivity results](../../comparisons/wrapped-angular-covariance/european-airfall/laacher-see-sensitivity.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Thickness–area fits](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
