# Askja eruption

**Steered Phase Shapes** · 208 accepted observations · 28–29 March 1875 · Preserved B, C and D fallout · 202 minima, six distal pits

The whole-Earth median map integrates to **2.862 km³**. The pointwise 25th and 75th percentile surfaces integrate to 2.466 and 3.02 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 1 | 0.793 | 100.0% | 202 | 2.255 | 0.405 |
| Quadrants | 1 | 1.571 | 100.0% | 202 | 1.818 | 0.916 |
| Outer distance band | 1 | 0.758 | 100.0% | 46 | 1.034 | 0.369 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 88.4° clockwise from 139.5°. It accounts for **0.051 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 163 km | 81.0° | 0/1 | 2/177 | 0 | 0 |
| 2 | 83.8 km | 81.0° | 1/1 | 19/152 | 0 | 0 |
| 4 | 41.3 km | 81.0° | — | 29/127 | 0 | 0 |
| 8 | 19.9 km | 81.0° | — | 35/92 | 0 | 0 |
| 16 | 11.2 km | 79.5° | — | 16/45 | 0 | 0 |
| 32 | 6.96 km | 79.5° | — | 6/22 | 0 | 0 |
| 64 | 4.46 km | 79.5° | — | 6/18 | 0 | 0 |
| 128 | 2.8 km | 79.5° | — | 2/10 | 0 | 0 |
| 256 | 1.63 km | 79.5° | — | 4/7 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
