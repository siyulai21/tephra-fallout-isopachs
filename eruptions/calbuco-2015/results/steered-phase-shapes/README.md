# Calbuco 2015 eruption

**Steered Phase Shapes** · 257 accepted observations · 22–23 April 2015 · April fallout · 257 sites including the Bahía Craft T7 interval

**0.2926 km³ of bulk fallout** includes 0.2511 km³ inside the 0.0625 cm isopach and 0.04154 km³ (14.2%) in the exponential tail. The quarter-perimeter screen retains 39 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 0.303 km³. The whole-Earth median map integrates directly to 0.6275 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.3618 and 1.489 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. The 0.5 cm line encloses only 159/257 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 188 | 1.370 | 92.6% | 8 | 1.951 | 0.728 |
| Quadrants | 188 | 1.636 | 94.7% | 8 | 2.034 | 1.155 |
| Outer distance band | 35 | 1.558 | 88.6% | 2 | 2.033 | 0.886 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0232 km³ (3.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 239 km | 42.0° | 9/127 | 3/5 | 11 | 9 |
| 1 | 90 km | 41.0° | 13/111 | 4/5 | 2 | 9 |
| 2 | 55.8 km | 41.0° | 10/96 | 1/2 | 0 | 6 |
| 4 | 40.3 km | 43.0° | 4/81 | 0/1 | 2 | 0 |
| 8 | 29 km | 46.5° | 3/61 | — | 7 | 1 |
| 16 | 19.4 km | 48.5° | 1/39 | — | 2 | 0 |
| 32 | 11.1 km | 50.5° | 1/12 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
