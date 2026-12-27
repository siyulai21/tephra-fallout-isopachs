# Tōya caldera-forming eruption

**Steered Phase Shapes** · 77 accepted observations · 109 ± 3 ka · Widespread Tōya ash and basal Unit 1 fallout · 77 sites

**32.65 km³ of bulk fallout** includes 23.14 km³ inside the 2.83 cm isopach and 9.508 km³ (29.1%) in the exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 32.36 km³. The whole-Earth median map integrates directly to 54.02 km³. The pointwise 25th and 75th percentile surfaces integrate to 23.44 and 329.3 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 50 | 1.450 | 96.2% | 7 | 0.473 | 1.420 |
| Quadrants | 50 | 1.562 | 97.5% | 7 | 0.491 | 1.020 |
| Outer distance band | 12 | 0.919 | 100.0% | 1 | 0.091 | 0.389 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 46.0° clockwise from 98.2°. It accounts for **7.98 km³ (14.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 459 km | 182.0° | 0/46 | 0/2 | 2 | 1 |
| 8 | 317 km | 184.0° | 7/42 | 0/2 | 2 | 1 |
| 16 | 130 km | 191.0° | 15/22 | — | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
