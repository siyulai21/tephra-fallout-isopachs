# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 83 accepted observations · 6–8 June 1912 · Episodes I–III, island ash and Katmai soil profiles

**27.27 km³ of bulk fallout** includes 16.45 km³ inside the 1.41 cm isopach and 10.81 km³ (39.7%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 25.78 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 27.27 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 47.76 km³. The pointwise 25th and 75th percentile surfaces integrate to 20.63 and 131.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 66 | 1.522 | 100.0% | 10 | 0.735 | 0.795 |
| Quadrants | 66 | 1.738 | 95.9% | 10 | 1.021 | 1.116 |
| Outer distance band | 20 | 1.332 | 100.0% | 1 | 0.715 | 0.670 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.473 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 755 km | 114.0° | 2/60 | 0/8 | 1 | 0 |
| 4 | 489 km | 114.0° | 2/49 | 0/8 | 6 | 0 |
| 8 | 315 km | 114.0° | 5/42 | 0/8 | 6 | 0 |
| 16 | 154 km | 113.5° | 17/33 | 0/8 | 3 | 1 |
| 32 | 77.4 km | 113.0° | 3/8 | 0/7 | 3 | 0 |
| 64 | 48.9 km | 113.0° | 3/6 | 0/7 | 1 | 0 |
| 128 | 31.4 km | 113.0° | 1/3 | 0/5 | 0 | 0 |
| 256 | 19.5 km | 112.5° | 0/2 | 1/3 | 0 | 0 |
| 512 | 11.3 km | 112.5° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.92 km | 112.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
