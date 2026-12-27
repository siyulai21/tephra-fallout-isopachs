# Cordón Caulle 2011 eruption

**Steered Phase Shapes** · 101 accepted observations · June 2011 · Preserved fallout · 101 sites including three stream banks and five ports

**1.884 km³ of bulk fallout** includes 1.021 km³ inside the 1.41 cm isopach and 0.8627 km³ (45.8%) in the exponential tail. The quarter-perimeter screen retains 21 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 2.394 km³. The whole-Earth median map integrates directly to 4.968 km³. The pointwise 25th and 75th percentile surfaces integrate to 2.029 and 18.71 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.424 | 93.8% | 88 | 1.302 | 0.868 |
| Quadrants | 9 | 2.063 | 75.0% | 88 | 1.482 | 1.505 |
| Outer distance band | 2 | 1.531 | 100.0% | 22 | 1.936 | 1.094 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 129.9° clockwise from 183.2°. It accounts for **0.0181 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 413 km | 112.5° | 0/9 | 1/85 | 0 | 0 |
| 2 | 208 km | 111.5° | 2/9 | 4/74 | 0 | 1 |
| 4 | 74.1 km | 121.5° | 1/6 | 8/55 | 1 | 0 |
| 8 | 55.6 km | 123.5° | 2/5 | 2/38 | 1 | 0 |
| 16 | 44.6 km | 124.0° | 0/2 | 0/18 | 0 | 0 |
| 32 | 35.5 km | 124.5° | 1/2 | 3/9 | 0 | 0 |
| 64 | 26.7 km | 125.0° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
