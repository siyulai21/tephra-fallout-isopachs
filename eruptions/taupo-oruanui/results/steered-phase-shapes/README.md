# Taupō Ōruanui

**Steered Phase Shapes** · 55 accepted observations · c. 25.6 cal ka BP · Ōruanui fall units 1–10 and undivided Kawakawa Tephra

**195 km³ of bulk fallout** includes 143 km³ inside the 3.36 cm isopach and 52.05 km³ (26.7%) in the segmented exponential tail. The extended-perimeter screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 183.5 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 195 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 340.3 km³. The pointwise 25th and 75th percentile surfaces integrate to 153.5 and 1179 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 31 | 1.486 | 97.9% | 21 | 0.709 | 0.879 |
| Quadrants | 31 | 1.502 | 100.0% | 21 | 0.793 | 0.931 |
| Outer distance band | 13 | 1.249 | 100.0% | 1 | 0.208 | 0.552 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 62.7° clockwise from 291.1°. It accounts for **3.67 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.32e+03 km | 129.5° | 0/30 | 0/20 | 1 | 0 |
| 4 | 1.06e+03 km | 128.0° | 5/26 | 0/19 | 2 | 0 |
| 8 | 795 km | 124.5° | 6/16 | 0/16 | 4 | 0 |
| 16 | 540 km | 119.5° | 3/11 | 1/16 | 1 | 0 |
| 32 | 290 km | 111.0° | 2/5 | 0/11 | 0 | 0 |
| 64 | 39.7 km | 100.5° | 3/3 | 5/6 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
