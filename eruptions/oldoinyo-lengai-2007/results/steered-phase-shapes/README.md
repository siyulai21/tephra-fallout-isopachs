# Oldoinyo Lengai, 2007–08

**Steered Phase Shapes** · 146 accepted observations · 2007–08 CE · Cumulative ash and lapilli fall across all explosive phases

**0.01312 km³ of bulk fallout** includes 0.006343 km³ inside the 2 cm isopach and 0.006781 km³ (51.7%) in the segmented exponential tail. The quarter-perimeter screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.01298 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.01312 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.3679 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.08158 and 2.059 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 1.139 | 100.0% | 14 | 1.380 | 1.245 |
| Quadrants | 104 | 1.595 | 100.0% | 14 | 1.109 | 1.059 |
| Outer distance band | 14 | 0.570 | 100.0% | 5 | 0.950 | 0.289 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 66.6° clockwise from 6.5°. It accounts for **0.000598 km³ (4.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 11 km | 239.0° | 4/90 | 0/11 | 10 | 11 |
| 4 | 5.46 km | 239.5° | 21/39 | 3/4 | 7 | 1 |
| 8 | 3.04 km | 239.5° | 8/9 | 0/1 | 0 | 0 |
| 16 | 1.82 km | 238.5° | — | 0/1 | 0 | 0 |
| 32 | 1.17 km | 238.0° | — | 1/1 | 0 | 0 |
| 64 | 0.779 km | 237.5° | — | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
