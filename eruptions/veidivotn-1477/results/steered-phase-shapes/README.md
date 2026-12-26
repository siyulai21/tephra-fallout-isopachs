# Veiðivötn, 1477 CE

**Steered Phase Shapes** · 43 accepted observations · 1477 CE · Basaltic primary fallout across units

The whole-Earth median map integrates to **26.25 km³**. The pointwise 25th and 75th percentile surfaces integrate to 18.33 and 29.35 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 21 | 3.531 | 87.5% | 5 | 3.412 | 1.085 |
| Quadrants | 21 | 4.758 | 68.8% | 5 | 5.806 | 1.386 |
| Outer distance band | 8 | 1.226 | 100.0% | 0 | — | 0.692 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 138.8° clockwise from 164.9°. It accounts for **0.154 km³ (0.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 661 km | 73.5° | 0/21 | 0/5 | 0 | 1 |
| 2 | 311 km | 73.5° | 5/17 | 0/5 | 1 | 3 |
| 4 | 169 km | 73.5° | 4/11 | 0/5 | 0 | 2 |
| 8 | 102 km | 75.0° | 1/3 | 0/5 | 0 | 1 |
| 16 | 63.3 km | 75.0° | 0/1 | 0/5 | 1 | 0 |
| 32 | 38.2 km | 75.0° | 0/1 | 0/4 | 0 | 0 |
| 64 | 20.8 km | 75.0° | 0/1 | 0/1 | 0 | 0 |
| 128 | 8.31 km | 75.0° | 0/1 | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
