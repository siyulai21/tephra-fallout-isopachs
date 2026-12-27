# Minoan

**Steered Phase Shapes** · 169 accepted observations · 17th–16th century BCE · Precursory, Plinian and co-ignimbrite airfall · 169 sites

**35.25 km³ of bulk fallout** includes 29.08 km³ inside the 0.21 cm isopach and 6.171 km³ (17.5%) in the segmented exponential tail. The extended-perimeter screen retains 44 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 34.37 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 35.25 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 44.83 km³. The pointwise 25th and 75th percentile surfaces integrate to 23.81 and 122.1 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.499 | 95.5% | 64 | 1.404 | 0.839 |
| Quadrants | 89 | 1.610 | 98.8% | 64 | 1.774 | 1.012 |
| Outer distance band | 31 | 1.740 | 96.8% | 1 | 0.649 | 1.133 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **0.675 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 585 km | 94.5° | 4/76 | 0/64 | 5 | 0 |
| 4 | 449 km | 92.0° | 9/63 | 0/61 | 10 | 2 |
| 8 | 325 km | 90.5° | 10/48 | 1/56 | 8 | 1 |
| 16 | 171 km | 95.0° | 13/25 | 2/54 | 8 | 1 |
| 32 | 50.9 km | 109.5° | 11/11 | 3/44 | 0 | 1 |
| 64 | 26.1 km | 108.0° | 2/2 | 1/34 | 0 | 0 |
| 128 | 14.1 km | 106.5° | 1/1 | 3/26 | 0 | 0 |
| 256 | 6.8 km | 104.5° | — | 5/14 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
