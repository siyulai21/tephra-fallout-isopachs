# Aira caldera-forming eruption

**Steered Phase Shapes** · 214 accepted observations · ca. 30 ka · Ōsumi and later airborne ash · 158 of 214 sites give minima

The whole-Earth median map integrates to **1425 km³**. The pointwise 25th and 75th percentile surfaces integrate to 574.8 and 1502 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 41 | 4.869 | 62.5% | 158 | 1.063 | 1.939 |
| Quadrants | 41 | 2.025 | 100.0% | 158 | 0.896 | 1.217 |
| Outer distance band | 34 | 1.980 | 100.0% | 7 | 1.121 | 1.190 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 1/3 | 1 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **31.4 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.46e+03 km | 76.5° | 3/28 | 0/155 | 10 | 2 |
| 8 | 740 km | 84.0° | 18/21 | 4/144 | 0 | 7 |
| 16 | 374 km | 94.5° | 4/6 | 3/134 | 0 | 5 |
| 32 | 225 km | 102.0° | 3/4 | 1/113 | 1 | 0 |
| 64 | 145 km | 108.0° | — | 9/100 | 0 | 0 |
| 128 | 91.7 km | 112.5° | — | 14/76 | 0 | 0 |
| 256 | 52.9 km | 117.0° | — | 8/47 | 0 | 0 |
| 512 | 24.1 km | 118.5° | — | 17/25 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
