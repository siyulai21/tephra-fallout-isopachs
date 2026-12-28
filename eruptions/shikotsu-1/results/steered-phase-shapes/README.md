# Shikotsu caldera-forming eruption

**Steered Phase Shapes** · 416 accepted observations · ca. 45–46 ka · Preserved fallout including the Kamisatsunai, Nukanai and Tokachi-Ikeda sections

**282.7 km³ of bulk fallout** includes 244.2 km³ inside the 0.42 cm isopach and 38.52 km³ (13.6%) in the segmented exponential tail. The extended-perimeter screen retains 42 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 274.3 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 282.7 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 282.4 km³. The pointwise 25th and 75th percentile surfaces integrate to 145.1 and 624 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 238 | 1.155 | 95.4% | 58 | 1.057 | 0.598 |
| Quadrants | 238 | 1.644 | 98.0% | 58 | 0.980 | 1.082 |
| Outer distance band | 56 | 1.408 | 89.3% | 4 | 1.282 | 0.770 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.42 km³ (0.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 531 km | 111.5° | 6/187 | 0/54 | 28 | 11 |
| 32 | 216 km | 120.0° | 17/154 | 1/47 | 16 | 46 |
| 64 | 134 km | 118.0° | 5/110 | 1/43 | 8 | 7 |
| 128 | 88.6 km | 115.5° | 17/90 | 0/32 | 12 | 0 |
| 256 | 53.3 km | 111.5° | 19/52 | 7/21 | 11 | 1 |
| 512 | 24.6 km | 105.0° | 13/16 | 1/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
