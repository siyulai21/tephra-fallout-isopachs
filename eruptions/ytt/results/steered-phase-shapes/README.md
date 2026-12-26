# YTT

**Steered Phase Shapes** · 109 accepted observations · 73.88 ± 0.32 ka · Primary YTT airfall

The whole-Earth median map integrates to **1478 km³**. The pointwise 25th and 75th percentile surfaces integrate to 1358 and 1606 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** The 1 cm line encloses only 92/109 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 2.383 | 84.1% | 3 | 4.104 | 1.435 |
| Quadrants | 69 | 3.431 | 51.6% | 3 | 4.113 | 2.432 |
| Outer distance band | 7 | 1.882 | 85.7% | 0 | — | 1.208 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **173 km³ (11.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.47e+03 km | 322.5° | 1/67 | 0/3 | 0 | 1 |
| 2 | 2.96e+03 km | 319.5° | 4/66 | 0/3 | 1 | 3 |
| 4 | 2.47e+03 km | 318.0° | 10/52 | 0/3 | 6 | 4 |
| 8 | 1.95e+03 km | 313.5° | 15/33 | 0/2 | 8 | 2 |
| 16 | 1.26e+03 km | 307.5° | 5/11 | 0/2 | 3 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
