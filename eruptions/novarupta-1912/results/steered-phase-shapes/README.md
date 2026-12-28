# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 100 accepted observations · 6–8 June 1912 · Episodes I–III, island ash, Kodiak soil profiles and Cook Inlet reports

**31.02 km³ of bulk fallout** includes 18.79 km³ inside the 1.41 cm isopach and 12.24 km³ (39.4%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 29.37 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 31.02 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 54.34 km³. The pointwise 25th and 75th percentile surfaces integrate to 22.27 and 159.2 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 73 | 1.560 | 100.0% | 17 | 1.265 | 0.893 |
| Quadrants | 73 | 1.766 | 95.5% | 17 | 1.316 | 1.177 |
| Outer distance band | 21 | 1.117 | 100.0% | 3 | 1.030 | 0.527 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.481 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 857 km | 115.0° | 2/67 | 0/15 | 0 | 0 |
| 4 | 552 km | 115.0° | 3/56 | 0/15 | 6 | 0 |
| 8 | 360 km | 115.0° | 5/48 | 0/15 | 6 | 0 |
| 16 | 186 km | 114.5° | 9/39 | 0/14 | 3 | 2 |
| 32 | 81.5 km | 114.0° | 3/8 | 2/12 | 3 | 0 |
| 64 | 48.4 km | 114.0° | 3/6 | 0/8 | 1 | 0 |
| 128 | 30.4 km | 113.5° | 1/3 | 1/6 | 0 | 0 |
| 256 | 18.7 km | 113.5° | 0/2 | 1/3 | 0 | 0 |
| 512 | 10.6 km | 113.5° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.38 km | 113.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
