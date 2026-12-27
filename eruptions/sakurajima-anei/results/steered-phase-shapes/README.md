# Sakurajima An-ei (1779–1782), P2 airfall

**Steered Phase Shapes** · 97 accepted observations · 1779–1782 CE · P2 airfall · 97 sites including the Akechi volume per area range

**0.3265 km³ of bulk fallout** includes 0.2344 km³ inside the 2.38 cm isopach and 0.0921 km³ (28.2%) in the segmented exponential tail. The extended-perimeter screen retains 27 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3202 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3265 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 15.05 km³. The pointwise 25th and 75th percentile surfaces integrate to 5.845 and 45.58 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 83 | 1.551 | 93.2% | 5 | 0.480 | 1.082 |
| Quadrants | 83 | 1.525 | 98.5% | 5 | 0.251 | 1.038 |
| Outer distance band | 17 | 1.848 | 82.4% | 3 | 0.413 | 1.802 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 107.2° clockwise from 202.5°. It accounts for **0.0259 km³ (7.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 50.4 km | 71.5° | 2/81 | 0/2 | 1 | 0 |
| 4 | 32.5 km | 77.5° | 1/75 | 0/2 | 0 | 1 |
| 8 | 22.7 km | 81.5° | 4/67 | 0/1 | 6 | 0 |
| 16 | 16.2 km | 86.0° | 2/40 | — | 13 | 1 |
| 32 | 11 km | 91.5° | 4/27 | — | 9 | 1 |
| 64 | 7.06 km | 99.0° | 5/18 | — | 2 | 1 |
| 128 | 4.39 km | 108.5° | 6/11 | — | 3 | 0 |
| 256 | 2.82 km | 120.0° | 6/8 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
