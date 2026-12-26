# B-Tm

**Steered Phase Shapes** · 154 accepted observations · 946 CE · Airfall from both phases · 154 sites including Sakaehama 1

The whole-Earth median map integrates to **152.3 km³**. The pointwise 25th and 75th percentile surfaces integrate to 134.8 and 162 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 76 | 1.796 | 82.5% | 34 | 2.636 | 0.900 |
| Quadrants | 76 | 1.782 | 90.0% | 34 | 5.267 | 0.839 |
| Outer distance band | 23 | 1.143 | 95.7% | 0 | — | 0.462 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 2/3 | 2 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **1.18 km³ (0.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.3e+03 km | 99.0° | 3/72 | 0/34 | 3 | 1 |
| 2 | 1.26e+03 km | 99.0° | 11/53 | 1/33 | 6 | 4 |
| 4 | 601 km | 99.0° | 19/36 | 1/33 | 1 | 1 |
| 8 | 268 km | 99.0° | 8/20 | 1/27 | 0 | 1 |
| 16 | 142 km | 100.5° | 1/10 | 1/24 | 0 | 3 |
| 32 | 81.5 km | 100.5° | 0/9 | 1/16 | 0 | 1 |
| 64 | 46.4 km | 100.5° | 0/6 | 6/13 | 1 | 1 |
| 128 | 23.8 km | 100.5° | 2/3 | 1/4 | 0 | 1 |
| 256 | 8.56 km | 100.5° | — | 2/3 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
