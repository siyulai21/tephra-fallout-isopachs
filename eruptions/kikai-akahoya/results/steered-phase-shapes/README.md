# Kikai–Akahoya eruption

**Steered Phase Shapes** · 188 accepted observations · 7.3 ka · Plinian fallout, Unit A

The whole-Earth median map integrates to **7.593 km³**. The pointwise 25th and 75th percentile surfaces integrate to 7.122 and 7.932 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 160 | 1.326 | 84.5% | 18 | 1.457 | 0.515 |
| Quadrants | 160 | 2.243 | 76.6% | 18 | 2.727 | 1.065 |
| Outer distance band | 47 | 0.682 | 100.0% | 0 | — | 0.255 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.4° clockwise from 127.4°. It accounts for **0.346 km³ (4.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 247 km | 69.0° | 1/153 | 0/18 | 3 | 0 |
| 4 | 174 km | 69.0° | 7/141 | 0/18 | 3 | 0 |
| 8 | 137 km | 69.0° | 6/123 | 0/18 | 3 | 0 |
| 16 | 109 km | 69.0° | 5/91 | 0/12 | 4 | 0 |
| 32 | 83.8 km | 69.0° | 3/53 | 0/10 | 1 | 0 |
| 64 | 56.9 km | 67.5° | 5/14 | 0/4 | 0 | 0 |
| 128 | 21.8 km | 67.5° | 0/5 | 0/4 | 2 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
