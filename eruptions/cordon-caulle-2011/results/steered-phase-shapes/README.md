# Cordón Caulle 2011 eruption

**Steered Phase Shapes** · 105 accepted observations · June 2011 · Preserved fallout · 105 sites including four forest locations, three stream banks and five ports

**2.047 km³ of bulk fallout** includes 1.122 km³ inside the 1.19 cm isopach and 0.925 km³ (45.2%) in the exponential tail. The quarter-perimeter screen retains 22 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 2.372 km³. The whole-Earth median map integrates directly to 4.502 km³. The pointwise 25th and 75th percentile surfaces integrate to 1.899 and 16.06 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.223 | 100.0% | 92 | 1.235 | 0.772 |
| Quadrants | 9 | 1.869 | 87.5% | 92 | 1.444 | 1.329 |
| Outer distance band | 2 | 1.169 | 100.0% | 23 | 1.454 | 0.761 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 129.9° clockwise from 183.2°. It accounts for **0.0165 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 399 km | 110.0° | 0/9 | 1/88 | 0 | 0 |
| 2 | 207 km | 108.5° | 2/9 | 3/77 | 0 | 1 |
| 4 | 73.5 km | 120.0° | 1/6 | 10/58 | 1 | 0 |
| 8 | 55.1 km | 122.5° | 2/5 | 2/39 | 1 | 0 |
| 16 | 44.1 km | 123.5° | 0/2 | 0/18 | 0 | 0 |
| 32 | 35 km | 124.0° | 2/2 | 3/9 | 0 | 0 |
| 64 | 26.2 km | 125.0° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
