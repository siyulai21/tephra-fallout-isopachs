# Sakurajima Bunmei (1471–1476), P3 airfall

**Steered Phase Shapes** · 115 accepted observations · 1471–1476 CE · P3 fallout · 115 sites including Matsumoto trench 6

The whole-Earth median map integrates to **2.187 km³**. The pointwise 25th and 75th percentile surfaces integrate to 1.624 and 2.367 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 105 | 3.522 | 69.1% | 2 | 3.856 | 1.300 |
| Quadrants | 105 | 2.828 | 69.0% | 2 | 0.781 | 1.592 |
| Outer distance band | 24 | 1.235 | 91.7% | 0 | — | 0.581 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.075 km³ (3.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 67.3 km | 81.0° | 1/101 | 0/2 | 1 | 0 |
| 8 | 41.6 km | 75.0° | 8/91 | 0/2 | 8 | 0 |
| 16 | 28.6 km | 67.5° | 9/68 | 0/2 | 8 | 0 |
| 32 | 20.3 km | 61.5° | 13/43 | 0/2 | 7 | 1 |
| 64 | 13.8 km | 54.0° | 2/22 | 0/2 | 2 | 0 |
| 128 | 8.72 km | 39.0° | 1/17 | 0/1 | 5 | 0 |
| 256 | 4.95 km | 12.0° | 3/12 | — | 3 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
