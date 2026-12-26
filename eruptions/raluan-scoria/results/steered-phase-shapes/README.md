# Raluan Scoria, New Britain

**Steered Phase Shapes** · 26 accepted observations · ~6.9 ka (radiocarbon BP) · Entire basaltic Raluan Scoria Fall Member

The whole-Earth median map integrates to **0.2032 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.1793 and 0.2286 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** Steered Phase Shapes has insufficient training support in 1 held-out fold. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.569 | 91.7% | 2 | 5.846 | 0.585 |
| Quadrants | 2 | 0.806 | 100.0% | 0 | — | 0.372 |
| Outer distance band | 7 | 0.763 | 100.0% | 0 | — | 0.334 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 291.2° clockwise from 285.9°. It accounts for **0.0578 km³ (28.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 28.1 km | 250.5° | 0/24 | 0/2 | 0 | 0 |
| 8 | 18 km | 250.5° | 3/23 | 0/1 | 0 | 0 |
| 16 | 13.4 km | 250.5° | 2/13 | 0/1 | 1 | 0 |
| 32 | 10.6 km | 250.5° | 1/6 | 0/1 | 0 | 0 |
| 64 | 8.5 km | 250.5° | 1/2 | 0/1 | 1 | 0 |
| 128 | 6.48 km | 250.5° | 0/1 | 0/1 | 0 | 0 |
| 256 | 4.19 km | 250.5° | 0/1 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
