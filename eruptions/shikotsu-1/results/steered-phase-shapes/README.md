# Shikotsu caldera-forming eruption

**Steered Phase Shapes** · 382 accepted observations · ca. 45–46 ka · Preserved fallout including Chitose and the Taishō, Obihiro and Chūrui surveys

**281.6 km³ of bulk fallout** includes 242.9 km³ inside the 0.42 cm isopach and 38.65 km³ (13.7%) in the segmented exponential tail. The extended-perimeter screen retains 42 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 273.1 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 281.6 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 281.1 km³. The pointwise 25th and 75th percentile surfaces integrate to 142.8 and 629.1 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 236 | 1.175 | 96.3% | 57 | 1.066 | 0.600 |
| Quadrants | 236 | 1.643 | 98.1% | 57 | 0.974 | 1.075 |
| Outer distance band | 58 | 1.434 | 87.9% | 3 | 1.423 | 0.782 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.43 km³ (0.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.15e+03 km | 103.5° | 1/221 | 2/57 | 7 | 1 |
| 16 | 517 km | 108.0° | 7/185 | 0/53 | 28 | 8 |
| 32 | 198 km | 118.0° | 16/152 | 1/47 | 16 | 36 |
| 64 | 128 km | 116.5° | 5/109 | 1/43 | 8 | 6 |
| 128 | 86.2 km | 114.5° | 17/90 | 0/32 | 11 | 0 |
| 256 | 53.3 km | 110.5° | 19/52 | 6/21 | 11 | 3 |
| 512 | 25.3 km | 105.0° | 13/16 | 2/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
