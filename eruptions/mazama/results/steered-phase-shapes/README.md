# Mazama

**Steered Phase Shapes** · 339 accepted observations · 7,682–7,584 cal yr BP · Climactic airfall · 339 sites including eleven Glacier National Park profiles

**103.5 km³ of bulk fallout** includes 79.59 km³ inside the 1.19 cm isopach and 23.89 km³ (23.1%) in the exponential tail. The quarter-perimeter screen retains 37 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 106.2 km³. The whole-Earth median map integrates directly to 127.3 km³. The pointwise 25th and 75th percentile surfaces integrate to 76.15 and 237.8 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 53 | 1.851 | 89.1% | 131 | 0.648 | 1.339 |
| Quadrants | 53 | 1.956 | 95.1% | 131 | 1.152 | 1.695 |
| Outer distance band | 21 | 1.522 | 95.2% | 1 | 0.050 | 0.968 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **3.37 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.82e+03 km | 35.5° | 1/44 | 0/131 | 8 | 4 |
| 2 | 1.35e+03 km | 35.5° | 9/37 | 0/129 | 1 | 3 |
| 4 | 964 km | 35.5° | 9/25 | 1/123 | 3 | 8 |
| 8 | 644 km | 35.5° | 11/19 | 0/122 | 1 | 5 |
| 16 | 323 km | 37.5° | 6/11 | 1/119 | 1 | 7 |
| 32 | 145 km | 39.0° | 2/5 | 7/112 | 0 | 2 |
| 64 | 93.7 km | 38.0° | 1/3 | 9/80 | 0 | 1 |
| 128 | 63.5 km | 37.0° | 2/2 | 7/35 | 0 | 0 |
| 256 | 41.5 km | 35.5° | — | 4/14 | 0 | 0 |
| 512 | 23.2 km | 34.5° | — | 1/4 | 0 | 0 |
| 1024 | 7.89 km | 34.0° | — | 1/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
