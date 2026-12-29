# Aso-4

**Steered Phase Shapes** · 128 accepted observations · 86.4 ± 1.1 ka · Aso-4 fallout including 4X, LM8, the Nojiri host limit and Kamoenai · 128 sites

**546.4 km³ of bulk fallout** includes 268.6 km³ inside the 2.38 cm isopach and 277.7 km³ (50.8%) in the segmented exponential tail. The quarter-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 525.7 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 546.4 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 439.4 km³. The pointwise 25th and 75th percentile surfaces integrate to 271.9 and 860.6 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 91 | 1.566 | 90.5% | 6 | 1.498 | 1.080 |
| Quadrants | 91 | 1.812 | 100.0% | 6 | 0.867 | 1.671 |
| Outer distance band | 24 | 1.992 | 70.8% | 1 | 3.182 | 0.988 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **23.3 km³ (4.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.06e+03 km | 52.5° | 2/76 | 0/6 | 14 | 3 |
| 4 | 1.78e+03 km | 55.0° | 21/48 | 1/4 | 13 | 5 |
| 8 | 908 km | 111.5° | 17/28 | 0/2 | 0 | 2 |
| 16 | 571 km | 120.5° | 4/11 | 0/2 | 2 | 0 |
| 32 | 290 km | 124.5° | 2/4 | 0/2 | 2 | 0 |
| 64 | 117 km | 124.0° | 1/1 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
