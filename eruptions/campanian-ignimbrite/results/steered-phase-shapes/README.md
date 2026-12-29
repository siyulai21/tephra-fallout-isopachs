# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall

**Steered Phase Shapes** · 225 accepted observations · 39.85 ± 0.14 ka · Plinian and co-ignimbrite airfall (Y-5) with separate Lake Ohrid terrace cores

**421.6 km³ of bulk fallout** includes 290.2 km³ inside the 1.41 cm isopach and 131.4 km³ (31.2%) in the segmented exponential tail. The extended-perimeter screen retains 36 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 393.1 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 421.6 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 448.2 km³. The pointwise 25th and 75th percentile surfaces integrate to 240.6 and 1021 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#campanian-ignimbrite) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 146 | 2.021 | 94.0% | 56 | 1.282 | 1.504 |
| Quadrants | 146 | 1.907 | 96.9% | 56 | 1.644 | 1.550 |
| Outer distance band | 52 | 1.643 | 96.2% | 1 | 0.430 | 0.877 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.4° clockwise from 263.2°. It accounts for **6.6 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.84e+03 km | 71.0° | 6/123 | 0/56 | 19 | 0 |
| 4 | 2.04e+03 km | 71.0° | 15/87 | 0/55 | 10 | 0 |
| 8 | 1.3e+03 km | 71.5° | 22/67 | 1/51 | 8 | 2 |
| 16 | 410 km | 77.0° | 16/39 | 1/44 | 5 | 2 |
| 32 | 105 km | 84.0° | 6/24 | 0/36 | 5 | 0 |
| 64 | 32.5 km | 87.0° | 14/14 | 13/19 | 0 | 0 |
| 128 | 20.8 km | 87.5° | 1/1 | 3/7 | 0 | 0 |
| 256 | 14.6 km | 87.5° | — | 1/5 | 0 | 0 |
| 512 | 10.6 km | 87.5° | — | 0/4 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
