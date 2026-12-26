# Minoan

**Steered Phase Shapes** · 168 accepted observations · 17th–16th century BCE · Plinian and co-ignimbrite airfall

The whole-Earth median map integrates to **59.58 km³**. The pointwise 25th and 75th percentile surfaces integrate to 50.6 and 63.59 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.650 | 94.2% | 63 | 2.019 | 0.864 |
| Quadrants | 89 | 1.759 | 90.5% | 63 | 2.532 | 1.018 |
| Outer distance band | 31 | 1.912 | 80.6% | 0 | — | 1.305 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **1.29 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 640 km | 96.0° | 4/76 | 0/63 | 4 | 0 |
| 4 | 470 km | 93.0° | 9/63 | 0/61 | 11 | 2 |
| 8 | 331 km | 90.0° | 10/48 | 1/56 | 8 | 1 |
| 16 | 175 km | 94.5° | 13/25 | 2/54 | 8 | 1 |
| 32 | 54.9 km | 109.5° | 11/11 | 3/44 | 0 | 1 |
| 64 | 29.1 km | 109.5° | 2/2 | 1/34 | 0 | 0 |
| 128 | 16.4 km | 108.0° | 1/1 | 3/26 | 0 | 0 |
| 256 | 8.41 km | 105.0° | — | 3/14 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
