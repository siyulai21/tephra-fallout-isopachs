> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/tajogaite-2021/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Tajogaite eruption, La Palma

**Steered Phase Shapes** · 285 accepted observations · 19 September–13 December 2021 · Ash and lapilli at 285 sites · three additional sections

**0.03126 km³ of bulk fallout** includes 0.01885 km³ inside the 0.707 cm isopach and 0.01242 km³ (39.7%) in the segmented exponential tail. The quarter-perimeter screen retains 29 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.03075 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.03126 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.1678 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.06234 and 0.5323 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#tajogaite-2021) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 263 | 1.153 | 98.2% | 21 | 0.239 | 0.531 |
| Quadrants | 263 | 1.219 | 98.8% | 21 | 0.327 | 0.553 |
| Outer distance band | 72 | 1.366 | 94.4% | 0 | — | 0.752 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 13.3° clockwise from 273.3°. It accounts for **0.000897 km³ (2.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 30 km | 210.0° | 3/258 | 0/21 | 5 | 0 |
| 1 | 17.7 km | 213.5° | 20/234 | 0/20 | 12 | 0 |
| 2 | 9.16 km | 219.0° | 30/207 | 0/17 | 1 | 0 |
| 4 | 6.16 km | 222.0° | 29/175 | 0/15 | 2 | 0 |
| 8 | 4.62 km | 224.0° | 20/138 | 0/12 | 2 | 0 |
| 16 | 3.45 km | 226.5° | 11/89 | 0/9 | 6 | 0 |
| 32 | 2.4 km | 229.0° | 7/43 | 0/3 | 6 | 0 |
| 64 | 1.45 km | 232.0° | 12/23 | 1/1 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/tajogaite-2021/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/tajogaite-2021/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
