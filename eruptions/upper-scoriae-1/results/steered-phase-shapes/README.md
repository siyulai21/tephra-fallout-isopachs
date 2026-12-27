# Upper Scoriae 1, Santorini

**Steered Phase Shapes** · 42 accepted observations · 80.8 ± 2.9 ka · Both US1-A pumice falls and undifferentiated marine ash

**5.219 km³ of bulk fallout** includes 1.647 km³ inside the 16 cm isopach and 3.572 km³ (68.4%) in the exponential tail. The quarter-perimeter screen retains 15 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 7.88 km³. The whole-Earth median map integrates directly to 125 km³. The pointwise 25th and 75th percentile surfaces integrate to 37.81 and 595.1 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 5 | 2.393 | 100.0% | 36 | 0.834 | 2.606 |
| Quadrants | 5 | 1.901 | 100.0% | 36 | 1.163 | 1.548 |
| Outer distance band | 5 | 3.851 | 100.0% | 5 | 1.244 | 8.144 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 87.6° clockwise from 274.2°. It accounts for **7.43 km³ (5.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 322 km | 206.5° | 0/4 | 0/35 | 0 | 1 |
| 16 | 108 km | 209.5° | 2/2 | 0/35 | 0 | 1 |
| 32 | 29.3 km | 210.5° | — | 1/34 | 0 | 0 |
| 64 | 14.1 km | 209.0° | — | 1/31 | 0 | 0 |
| 128 | 7.71 km | 208.5° | — | 2/16 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
