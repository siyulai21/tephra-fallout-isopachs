# Sakurajima An-ei (1779–1782), P2 airfall

The all-bearing fit rounds the western shoulder through the vent meridian. The 4 cm line reaches 11.5 km west and 38.6 km east. The only section west of the meridian is 0.86 km west of it. [Comparison with the earlier teal fit](../../comparisons/wrapped-angular-covariance/crosswind/anei-contours.png) [Three-scale comparison](../../comparisons/wrapped-angular-covariance/crosswind/maps/sakurajima-anei.png) · [Fit and held-out predictions](results/wrapped-crosswind/README.md) · [Four volume estimates](results/wrapped-crosswind/volume-methods/volume-methods.csv) · [Thickness–area plot](results/wrapped-crosswind/volume-methods/thickness-area.png)

The VEI 4 eruption began on 8 November 1779. Pumice-fall sections near Sakurajima define an easterly lobe. Five contemporary ash depths extend the quantitative field from Shikoku to central Honshu, including 0.4 mm at Akechi and about 6 mm at Tatsunokuchi. The input combines 72 point thicknesses and two local ranges. A 4 cm marine horizon has a less secure age assignment.

[Source audit](../../data/audits/Sakurajima-historical/README.md) · [Observation atlas](observations/README.md) · [Candidate-model comparison](../../comparisons/wrapped-angular-covariance/historical-sakurajima.md)

[Revised wrapped contours at three scales](../../comparisons/wrapped-angular-covariance/source-continuation/maps/sakurajima-anei.png) · [Source-continuation fit and four volume estimates](results/wrapped-source-continuation/README.md) · [Matched geographic tests](../../comparisons/wrapped-angular-covariance/source-continuation/README.md)

## Volumes and geographic prediction

Each estimate integrates the median thickness on its map. The conditional range integrates the pointwise 25th and 75th percentiles of thickness over the same area. The 50% probability refers to thickness at each location. A single probability for total volume does not follow from these endpoints.

| Method | Integration area | Median map (km³) | Q25–Q75 thickness maps (km³) | Held-out score ↓ | 95% predictive coverage |
|---|---|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | whole Earth | **4.12** | 1.94–10.1 | 1.837 | 88.9% |

Lower scores indicate better geographic prediction. Coverage counts exact withheld measurements. A dagger marks a fit, integration or validation warning.

## Full deposits and near-vent detail

Each full map follows the thickest power-of-two contour enclosing at least 95% of the fitted locations, with a 1 cm minimum. The title gives the actual count, including when that minimum prevents 95% coverage. Global volumes include the thinner tail. The innermost line is the thickest doubling level enclosing an accepted location. The near-vent window expands from the proximal sites until eligible contours are visible. The curve sums all patches at each displayed thickness.

![Sakurajima An-ei (1779–1782), P2 airfall · Wrapped angular covariance. Full deposit, near-vent detail and thickness versus square root of area.](results/wrapped-angular-covariance/deposit.png)
