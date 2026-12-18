# Tajogaite eruption, La Palma

**Eruption age** 19 September–13 December 2021 · **Mapped fallout** Ash and lapilli fallout from the full eruption. [Dating reference](https://doi.org/10.5479/si.GVP.BGVN202202-383010)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 282 | 262 | 20 | 0 | 0 |

This reconstruction combines 253 field totals from Shatto et al., nine complete sections from Bonadonna et al. and 20 early partial sums from Romero et al. The map origin at 17.8647° W, 28.6126° N follows the survey distance reference. The vents evolved along a fissure. The origin cannot resolve that history.

The [584 source records](../../data/audits/tajogaite-2021/localities.csv) include 151 distinct zero reports retained for inspection. No common detection limit is documented. A further 66 observations have the count, location and precision expected of the drone-derived height differences. Individual method flags are missing. We keep these outside the bed fit. The [field audit](../../data/audits/tajogaite-2021/README.md) also records rejected and conflicting depths.

[Reported CSV](../../data/inputs/tajogaite-2021-field-surveys-reported.csv) · [Fitting CSV](../../data/inputs/tajogaite-2021-field-surveys-fitting.csv) · [Sources](../../data/sources/tajogaite-2021/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

**The whole-Earth result is dominated by extrapolation.** No accepted depth lies beyond about 21 km. The [median map](../../comparisons/survey-extent.md) places 86.5% of its volume beyond that radius and 92.4% outside the site hull. Its conditional upper tail is too weakly constrained to establish a plausible total for this eruption.

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Measured geographic score ↓ | [Mean 95% coverage across blocks (measured beds)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.141** | 0.0403–0.763 | 0.0278–279 | 1.083 | 99.2% |

The map integrals use pointwise thickness quantiles. The conditional interval uses spatially coherent draws. Its upper endpoint changed from about 597 to 181, 280 and 279 km³ with increasing draw counts. The final refinement meets the numerical criterion. It cannot validate the distal decay.

In a [development test](../../comparisons/wrapped-angular-covariance/partial-exposure/README.md), fitting the 20 partial sums as lower bounds raises the median integral by quadrature from 0.14055 to 0.16360 km³ (+16.4%). Of the 0.0231 km³ increase, 0.0208 lies beyond 30 km, outside the survey. This contrast mostly measures how the model extends the deposit offshore.

The geographic forecasts cover 260 of 262 measured beds in their nominal 95% intervals. The table weights populated folds equally. The 20 partial sums enter training as points at their reported minima. In validation each minimum contributes a one-sided exceedance score, averaging 0.225. The original packet also reports coverage across all points fitted at their recorded amounts, including minima.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv) · [Local interpolation comparisons](../../comparisons/wrapped-angular-covariance/idw-control/README.md#separate-editions)

## Isopachs at three scales

![Median thickness contours on La Palma and offshore at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 270 of 282 observations. The 32 cm innermost contour encloses the vent and three sites in one footprint. Terrain near the vent can predate the eruption. The shoreline uses the November 2026 Spanish municipal union, **BDLJE CC-BY 4.0 ign.es**. Seven original survey positions plot offshore with the older global mask. Independent heights and land cover support land at all seven. Coordinates stay fixed. The model integrates across land and ocean.

[Coastline, lava and position checks](../../data/audits/tajogaite-2021/POSITION.md) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/tajogaite-2021/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for the Tajogaite eruption](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.141 |
| Multi-segment exponential | 0.0227 |
| Power law | 2.55 |
| Weibull | 0.0180 |

The survey-majority screen retains 20 contour ranks. The three continuations share a 0.01094 km³ mapped core. The power law assigns 2.54 km³ beyond its outer fitted rank and diverges on an infinite plane. Its finite value depends on the Earth cutoff. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

## What can be checked on the island?

Over the same 176,639,072 valid raster cells inside the municipal boundary, the primary median integrates to **11.87 million m³**, against **28.07 million m³** for the deposited inverse-distance raster. The raster uses a different set of observations, including height changes. Neither surface is ground truth. At all 14 measured sites within 1 km, the fitted primary median is below the reading. The median primary-to-reading ratio is 0.404, compared with 0.914 for the local bed model. Good bed coverage therefore coexists with a substantial disagreement about primary deposition.

[Matched-area comparison and seven source sensitivities](../../data/audits/tajogaite-2021/SENSITIVITY.md) · [Raster reconstruction](../../data/audits/tajogaite-2021/RASTER.md) · [Independent section checks](../../data/audits/tajogaite-2021/CORAZONCILLO.md) · [Search record](../../data/audits/tajogaite-2021/SEARCH.md)
