# Cordón Caulle 2011 eruption

**Steered Phase Shapes** · 106 accepted observations · June 2011 · Preserved fallout · 106 sites including Brazo Rincón

**2.487 km³ of bulk fallout** includes 1.085 km³ inside the 1.19 cm isopach and 1.402 km³ (56.4%) in the segmented exponential tail. The quarter-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 2.359 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 2.487 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 4.614 km³. The pointwise 25th and 75th percentile surfaces integrate to 1.927 and 16.64 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 1.577 | 93.8% | 92 | 1.014 | 0.815 |
| Quadrants | 10 | 1.831 | 88.9% | 92 | 1.398 | 1.293 |
| Outer distance band | 2 | 1.196 | 100.0% | 23 | 1.324 | 0.725 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 129.9° clockwise from 183.2°. It accounts for **0.0118 km³ (0.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 389 km | 110.0° | 0/10 | 1/88 | 0 | 0 |
| 2 | 209 km | 108.5° | 2/9 | 3/77 | 1 | 1 |
| 4 | 72.7 km | 120.0° | 1/6 | 11/58 | 2 | 0 |
| 8 | 54.1 km | 122.5° | 2/5 | 2/39 | 2 | 0 |
| 16 | 42.9 km | 123.5° | 0/2 | 0/18 | 1 | 0 |
| 32 | 33.6 km | 124.5° | 2/2 | 3/9 | 0 | 0 |
| 64 | 24.4 km | 125.5° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
