# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 98 accepted observations · 6–8 June 1912 · Episodes I–III, island ash and Katmai soil profiles

**30.11 km³ of bulk fallout** includes 18.31 km³ inside the 1.41 cm isopach and 11.81 km³ (39.2%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 28.5 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 30.11 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 52.69 km³. The pointwise 25th and 75th percentile surfaces integrate to 21.96 and 151.1 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 72 | 1.576 | 100.0% | 17 | 1.311 | 0.891 |
| Quadrants | 72 | 1.764 | 95.4% | 17 | 1.315 | 1.174 |
| Outer distance band | 22 | 1.186 | 100.0% | 3 | 1.104 | 0.585 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.473 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 832 km | 115.0° | 1/66 | 0/15 | 1 | 0 |
| 4 | 538 km | 115.0° | 3/55 | 0/15 | 6 | 0 |
| 8 | 351 km | 115.0° | 5/47 | 0/15 | 6 | 0 |
| 16 | 180 km | 114.5° | 14/38 | 1/14 | 3 | 2 |
| 32 | 80.4 km | 114.0° | 3/8 | 2/12 | 3 | 0 |
| 64 | 48.1 km | 114.0° | 3/6 | 0/8 | 1 | 0 |
| 128 | 30.2 km | 114.0° | 1/3 | 1/6 | 0 | 0 |
| 256 | 18.6 km | 113.5° | 0/2 | 1/3 | 0 | 0 |
| 512 | 10.5 km | 113.5° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.35 km | 113.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
