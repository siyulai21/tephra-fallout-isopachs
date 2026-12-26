# Ilopango TBJ (total primary airfall)

**Steered Phase Shapes** · 168 accepted observations · 431 ± 2 CE (Smith et al.) · Total primary airfall

The whole-Earth median map integrates to **165.8 km³**. The pointwise 25th and 75th percentile surfaces integrate to 150.5 and 188.2 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 65 | 2.100 | 82.3% | 84 | 1.593 | 1.284 |
| Quadrants | 65 | 2.158 | 84.3% | 84 | 2.026 | 1.099 |
| Outer distance band | 31 | 1.372 | 96.8% | 8 | 0.862 | 0.610 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 19.2° clockwise from 202.0°. It accounts for **12.9 km³ (7.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 476 km | 162.0° | 1/60 | 1/80 | 1 | 0 |
| 8 | 236 km | 159.0° | 6/53 | 2/71 | 5 | 0 |
| 16 | 123 km | 157.5° | 13/34 | 2/63 | 12 | 1 |
| 32 | 65.1 km | 160.5° | 6/10 | 6/58 | 7 | 1 |
| 64 | 34.4 km | 169.5° | 2/3 | 20/43 | 1 | 3 |
| 128 | 16.2 km | 183.0° | — | 14/21 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
