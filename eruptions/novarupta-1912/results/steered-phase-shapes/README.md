# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 91 accepted observations · 6–8 June 1912 · Episodes I–III, island ash and Katmai soil profiles

**28.08 km³ of bulk fallout** includes 17.04 km³ inside the 1.41 cm isopach and 11.04 km³ (39.3%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 26.53 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 28.08 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 48.24 km³. The pointwise 25th and 75th percentile surfaces integrate to 20.9 and 132.8 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 67 | 1.549 | 97.2% | 15 | 1.080 | 0.873 |
| Quadrants | 67 | 1.741 | 95.9% | 15 | 1.155 | 1.152 |
| Outer distance band | 22 | 1.289 | 100.0% | 1 | 0.717 | 0.641 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.463 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 771 km | 115.5° | 1/61 | 0/13 | 1 | 0 |
| 4 | 502 km | 115.0° | 3/50 | 0/13 | 6 | 0 |
| 8 | 325 km | 115.0° | 5/42 | 0/13 | 6 | 0 |
| 16 | 158 km | 114.5° | 16/33 | 0/13 | 2 | 2 |
| 32 | 76.2 km | 114.5° | 3/8 | 2/12 | 2 | 0 |
| 64 | 47.1 km | 114.5° | 3/6 | 0/8 | 1 | 0 |
| 128 | 29.9 km | 114.5° | 1/3 | 1/6 | 0 | 0 |
| 256 | 18.4 km | 114.5° | 0/2 | 1/3 | 0 | 0 |
| 512 | 10.3 km | 114.0° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.15 km | 114.0° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
