# Sii Aks (Tseax), c. 1700

**Steered Phase Shapes** · 118 accepted observations · c. 1700 CE · Satellite and main-cone primary tephra fall

The whole-Earth median map integrates to **0.002802 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.002517 and 0.003001 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.663 | 94.0% | 25 | 1.179 | 0.919 |
| Quadrants | 89 | 1.687 | 98.6% | 25 | 1.227 | 1.062 |
| Outer distance band | 27 | 2.025 | 100.0% | 1 | 0.830 | 1.652 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 26.7° clockwise from 206.8°. It accounts for **4.86e-05 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.7 km | 19.0° | 0/75 | 0/25 | 14 | 0 |
| 2 | 2.97 km | 21.5° | 12/70 | 0/25 | 4 | 0 |
| 4 | 2.5 km | 22.5° | 18/58 | 0/25 | 3 | 0 |
| 8 | 2.13 km | 23.5° | 5/35 | 0/25 | 3 | 1 |
| 16 | 1.78 km | 24.0° | 5/23 | 0/25 | 4 | 1 |
| 32 | 1.44 km | 25.0° | 2/12 | 0/25 | 2 | 0 |
| 64 | 1.02 km | 27.0° | 5/6 | 3/16 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
