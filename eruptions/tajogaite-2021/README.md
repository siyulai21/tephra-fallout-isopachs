# Tajogaite eruption, La Palma

**Eruption age** 19 September–13 December 2021 · **Mapped fallout** Ash and lapilli fallout from the full eruption. [Dating reference](https://doi.org/10.5479/si.GVP.BGVN202202-383010)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 282 observations · **0.06871 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/tajogaite-2021-field-surveys-reported.csv) · [Fitting CSV](../../data/inputs/tajogaite-2021-field-surveys-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/tajogaite-2021/provenance.json)

[Phase observations](../../data/inputs/tajogaite-2021-phases.csv) · [287 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 263 complete, 21 partial, 3 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/tajogaite-2021-expanded-reported.csv) · [Fitting CSV](../../data/inputs/tajogaite-2021-expanded-fitting.csv) · [Phase assignments](../../data/audits/tajogaite-2021/PHASES.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 285 observations · **0.06897 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

Las Manchas, LP5 and the road beneath lava at DSLP-18 extend the 282-site survey shown below. Two uncertain exposures remain in the phase register only.

Stations surround the vent. The shoreline limits survey distance across many bearings, so marine gaps give little evidence for upwind thinning. The smooth inner contours miss 182 and 190 cm beds close to the evolving fissure. The flank rule leaves this map unchanged.

![Tajogaite eruption, La Palma at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 268 of 282 accepted records. The largest gap between station bearings spans 13.3° clockwise from 273.3°. It accounts for **0.00211 km³ (3.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 34.5 cm 0.149 km from the vent at 216.0° clockwise from north. The nearest accepted site is 0.384 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 262 | 1.094 | 98.9% | 20 | 0.241 |
| Quadrants | 262 | 1.215 | 96.4% | 20 | 0.353 |
| Outer distance band | 71 | 1.444 | 95.8% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.06871 | 0.02091 | 2.402 | 0.01703 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0291 and 0.206 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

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
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/README.md) | **0.141** | 0.0403–0.763 | 0.0278–279 | 1.083 | 99.2% |

The map integrals use pointwise thickness quantiles. The conditional interval uses spatially coherent draws. Its upper endpoint changed from about 597 to 181, 280 and 279 km³ with increasing draw counts. The final refinement meets the numerical criterion. It cannot validate the distal decay.

In a [development test](../../comparisons/wrapped-angular-covariance/partial-exposure/README.md), fitting the 20 partial sums as lower bounds raises the median integral by quadrature from 0.14055 to 0.16360 km³ (+16.4%). Of the 0.0231 km³ increase, 0.0208 lies beyond 30 km, outside the survey. This contrast mostly measures how the model extends the deposit offshore.

The geographic forecasts cover 260 of 262 measured beds in their nominal 95% intervals. The table weights populated folds equally. The 20 partial sums enter training as points at their reported minima. In validation each minimum contributes a one-sided exceedance score, averaging 0.225. The original packet also reports coverage across all points fitted at their recorded amounts, including minima.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv) · [Local interpolation comparisons](../../comparisons/wrapped-angular-covariance/idw-control/README.md#separate-editions)

## Isopachs at three scales

![Median thickness contours on La Palma and offshore at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 270 of 282 observations. The 32 cm innermost contour encloses the vent and three sites in one footprint. Terrain near the vent can predate the eruption. The shoreline uses the November 2026 Spanish municipal union, **BDLJE CC-BY 4.0 ign.es**. Seven original survey positions plot offshore with the older global mask. Independent heights and land cover support land at all seven. Coordinates stay fixed. The model integrates across land and ocean.

[Coastline, lava and position checks](../../data/audits/tajogaite-2021/POSITION.md) · [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/tajogaite-2021/coverage.csv)

**Geological review. Defer interpreting the affected feature.** Only corners show 16 cm and the small 32 cm loop misses LP27 northeast of the vent, with 190 cm measured versus 28 cm mapped. The clipped 2–4 cm arcs and inner 8–32 cm loops follow both dispersal axes, but two 80 cm beds southwest lie outside 32 cm. Symbols obscure the inner 8–32 cm loops while 1–4 cm extend offshore southwest and four southern 0.1 cm sites fall inside 1 cm. Compare the northeast and southwest high beds by survey and check the southern 0.1 cm sites against the outer contour.

### Direction and field support

The largest gap between station bearings spans 13.3° clockwise from 273.3°. It accounts for **0.00407 km³ (2.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.1 km | 210.0° | 7/233 | 0/19 | 24 | 0 |
| 2 | 10.1 km | 216.0° | 28/206 | 0/16 | 5 | 0 |
| 4 | 5.85 km | 217.5° | 31/174 | 0/14 | 2 | 0 |
| 8 | 3.57 km | 219.0° | 34/137 | 0/11 | 0 | 0 |
| 16 | 2.11 km | 220.5° | 47/88 | 0/8 | 0 | 0 |
| 32 | 0.662 km | 220.5° | 39/42 | 2/2 | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for the Tajogaite eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.141 |
| Multi-segment exponential | 0.0227 |
| Power law | 2.55 |
| Weibull | 0.0180 |

The survey-majority screen retains 20 contour ranks. The three continuations share a 0.01094 km³ mapped core. The power law assigns 2.54 km³ beyond its outer fitted rank and diverges on an infinite plane. Its finite value depends on the Earth cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

## What can be checked on the island?

Over the same 176,639,072 valid raster cells inside the municipal boundary, the primary median integrates to **11.87 million m³**, against **28.07 million m³** for the deposited inverse-distance raster. The raster uses a different set of observations, including height changes. Neither surface is ground truth. At all 14 measured sites within 1 km, the fitted primary median is below the reading. The median primary-to-reading ratio is 0.404, compared with 0.914 for the local bed model. Good bed coverage therefore coexists with a substantial disagreement about primary deposition.

[Matched-area comparison and seven source sensitivities](../../data/audits/tajogaite-2021/SENSITIVITY.md) · [Raster reconstruction](../../data/audits/tajogaite-2021/RASTER.md) · [Independent section checks](../../data/audits/tajogaite-2021/CORAZONCILLO.md) · [Search record](../../data/audits/tajogaite-2021/SEARCH.md)
