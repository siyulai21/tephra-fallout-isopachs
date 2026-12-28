# Upper Scoriae 2, Santorini

**Steered Phase Shapes** · 26 accepted observations · 54 ± 3 ka · US2-A pumice and undifferentiated marine fallout (CA10 and tentative upper X-1)

**0.8161 km³ of bulk fallout** includes 0.2219 km³ inside the 6.73 cm isopach and 0.5942 km³ (72.8%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.8853 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.8161 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 18.92 km³. The pointwise 25th and 75th percentile surfaces integrate to 5.643 and 112.1 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.459 | 100.0% | 14 | 0.871 | 0.766 |
| Quadrants | 11 | 1.249 | 100.0% | 14 | 1.004 | 0.700 |
| Outer distance band | 6 | 1.620 | 100.0% | 1 | 1.075 | 1.010 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 96.1° clockwise from 267.5°. It accounts for **0.0406 km³ (5.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118 km | 94.5° | 1/11 | 0/14 | 0 | 0 |
| 2 | 85.6 km | 91.5° | 2/11 | 0/13 | 0 | 1 |
| 4 | 61.1 km | 88.0° | 3/9 | 0/13 | 2 | 1 |
| 8 | 29.7 km | 80.0° | 0/5 | 1/12 | 0 | 1 |
| 16 | 10.4 km | 74.5° | 0/5 | 2/11 | 0 | 0 |
| 32 | 5.53 km | 74.0° | 0/3 | 0/4 | 0 | 0 |
| 64 | 3.06 km | 74.0° | — | 0/1 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
