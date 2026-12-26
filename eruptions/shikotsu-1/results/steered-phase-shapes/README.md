# Shikotsu caldera-forming eruption

**Steered Phase Shapes** · 296 accepted observations · ca. 45–46 ka · Preserved fallout · 296 sites including Shizukawa, Karumai and Gozensui

The whole-Earth median map integrates to **260.7 km³**. The pointwise 25th and 75th percentile surfaces integrate to 247.3 and 272.7 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 229 | 1.143 | 96.3% | 50 | 1.074 | 0.588 |
| Quadrants | 229 | 2.302 | 68.9% | 50 | 1.377 | 1.141 |
| Outer distance band | 63 | 1.308 | 95.2% | 3 | 2.406 | 0.714 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.09 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.09e+03 km | 105.0° | 5/214 | 1/50 | 7 | 0 |
| 16 | 614 km | 106.5° | 8/177 | 0/48 | 26 | 3 |
| 32 | 216 km | 117.0° | 16/144 | 0/44 | 16 | 1 |
| 64 | 133 km | 118.5° | 5/102 | 1/42 | 7 | 0 |
| 128 | 89.2 km | 117.0° | 17/84 | 0/31 | 11 | 0 |
| 256 | 56.7 km | 114.0° | 18/50 | 4/21 | 8 | 3 |
| 512 | 29.2 km | 108.0° | 13/16 | 2/2 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
