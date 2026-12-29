# Aso-4

**Steered Phase Shapes** · 129 accepted observations · 86.4 ± 1.1 ka · Aso-4 fallout including 4X, LM8, the Nojiri host limit, Kamoenai and Yamato Bank · 129 sites

**555.2 km³ of bulk fallout** includes 270.4 km³ inside the 2.38 cm isopach and 284.9 km³ (51.3%) in the segmented exponential tail. The quarter-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 534 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 555.2 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 442.9 km³. The pointwise 25th and 75th percentile surfaces integrate to 274.4 and 868.2 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 92 | 1.556 | 90.6% | 6 | 1.449 | 1.066 |
| Quadrants | 92 | 1.815 | 100.0% | 6 | 0.867 | 1.677 |
| Outer distance band | 25 | 1.856 | 72.0% | 1 | 2.927 | 0.943 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **23.9 km³ (4.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.08e+03 km | 52.0° | 2/77 | 0/6 | 14 | 3 |
| 4 | 1.8e+03 km | 54.0° | 22/49 | 1/4 | 14 | 5 |
| 8 | 907 km | 111.5° | 18/29 | 0/2 | 0 | 2 |
| 16 | 567 km | 120.5° | 5/12 | 0/2 | 2 | 0 |
| 32 | 286 km | 124.0° | 2/4 | 0/2 | 2 | 0 |
| 64 | 115 km | 123.5° | 1/1 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
