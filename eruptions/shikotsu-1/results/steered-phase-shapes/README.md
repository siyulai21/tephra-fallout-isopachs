# Shikotsu caldera-forming eruption

**Steered Phase Shapes** · 296 accepted observations · ca. 45–46 ka · Preserved fallout · 296 sites including Shizukawa, Karumai and Gozensui

**205.8 km³ of bulk fallout** includes 127.2 km³ inside the 4 cm isopach and 78.63 km³ (38.2%) in the exponential tail. The quarter-perimeter screen retains 29 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 214.4 km³. The whole-Earth median map integrates directly to 258.6 km³. The pointwise 25th and 75th percentile surfaces integrate to 137.1 and 548.3 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 229 | 1.197 | 96.6% | 50 | 0.897 | 0.597 |
| Quadrants | 229 | 1.736 | 98.3% | 50 | 1.208 | 1.142 |
| Outer distance band | 63 | 1.354 | 96.8% | 3 | 1.692 | 0.821 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.1 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.08e+03 km | 105.0° | 5/214 | 1/50 | 7 | 0 |
| 16 | 605 km | 106.5° | 8/177 | 0/48 | 26 | 3 |
| 32 | 213 km | 117.5° | 17/144 | 0/44 | 16 | 1 |
| 64 | 132 km | 118.0° | 5/102 | 1/42 | 7 | 0 |
| 128 | 88.7 km | 116.5° | 17/84 | 0/31 | 11 | 0 |
| 256 | 56.4 km | 113.5° | 18/50 | 4/21 | 8 | 3 |
| 512 | 28.9 km | 108.5° | 13/16 | 2/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
