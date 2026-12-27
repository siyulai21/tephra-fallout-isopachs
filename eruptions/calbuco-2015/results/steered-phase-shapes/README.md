# Calbuco 2015 eruption

**Steered Phase Shapes** · 269 accepted observations · 22–23 April 2015 · April fallout · 269 sites including the Romero transects

**0.3118 km³ of bulk fallout** includes 0.2515 km³ inside the 0.0625 cm isopach and 0.06031 km³ (19.3%) in the segmented exponential tail. The quarter-perimeter screen retains 39 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3069 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3118 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.6302 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.3579 and 1.592 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. The 0.5 cm line encloses only 169/269 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 200 | 1.372 | 93.2% | 8 | 2.135 | 0.732 |
| Quadrants | 200 | 1.661 | 94.8% | 8 | 2.034 | 1.174 |
| Outer distance band | 38 | 1.376 | 100.0% | 2 | 2.218 | 0.789 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0146 km³ (4.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 238 km | 42.0° | 9/137 | 3/5 | 11 | 9 |
| 1 | 92.7 km | 41.5° | 14/121 | 4/5 | 2 | 9 |
| 2 | 57.9 km | 41.5° | 11/106 | 1/2 | 0 | 6 |
| 4 | 41 km | 43.5° | 4/90 | 0/1 | 2 | 0 |
| 8 | 29.1 km | 46.5° | 3/69 | — | 7 | 1 |
| 16 | 19.3 km | 49.0° | 1/45 | — | 3 | 0 |
| 32 | 10.9 km | 51.5° | 1/16 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
