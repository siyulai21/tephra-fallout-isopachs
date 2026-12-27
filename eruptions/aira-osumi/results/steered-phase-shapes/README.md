# Aira caldera-forming eruption

**Steered Phase Shapes** · 218 accepted observations · ca. 30 ka · Ōsumi and later airborne ash · 158 of 218 sites give minima

**322.4 km³ of bulk fallout** includes 146.8 km³ inside the 4 cm isopach and 175.6 km³ (54.5%) in the segmented exponential tail. The quarter-perimeter screen retains 31 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 287.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 322.4 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 354.5 km³. The pointwise 25th and 75th percentile surfaces integrate to 188.1 and 813.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 45 | 1.874 | 100.0% | 158 | 1.001 | 1.822 |
| Quadrants | 45 | 1.965 | 93.0% | 158 | 0.815 | 1.562 |
| Outer distance band | 37 | 1.390 | 100.0% | 7 | 1.121 | 0.739 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **4.3 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.4e+03 km | 70.5° | 3/32 | 0/155 | 6 | 2 |
| 8 | 850 km | 75.0° | 11/24 | 1/144 | 0 | 3 |
| 16 | 399 km | 86.0° | 5/7 | 3/134 | 0 | 5 |
| 32 | 210 km | 101.5° | 4/4 | 1/113 | 1 | 0 |
| 64 | 133 km | 109.5° | — | 10/100 | 0 | 0 |
| 128 | 86.5 km | 114.5° | — | 12/76 | 0 | 0 |
| 256 | 53.7 km | 117.0° | — | 7/47 | 0 | 0 |
| 512 | 26.9 km | 116.0° | — | 16/25 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
