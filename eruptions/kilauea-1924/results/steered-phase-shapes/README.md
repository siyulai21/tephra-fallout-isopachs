# Kīlauea, May 1924

**Steered Phase Shapes** · 196 accepted observations · 11–27 May 1924 · Ash and lapilli fall from the full Halemaʻumaʻu explosion sequence

The whole-Earth median map integrates to **0.01105 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.01021 and 0.01174 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 6.476 | 75.0% | 7 | 3.773 | 1.367 |
| Quadrants | 10 | 7.183 | 75.0% | 7 | 4.524 | 1.527 |
| Outer distance band | 5 | 4.963 | 80.0% | 1 | 14.999 | 1.460 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 24.7° clockwise from 331.7°. It accounts for **0.000407 km³ (3.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.65 km | 48.0° | 0/9 | 0/7 | 0 | 0 |
| 2 | 3.97 km | 45.0° | 0/7 | 1/7 | 0 | 8 |
| 4 | 2.76 km | 39.0° | 1/5 | 1/7 | 0 | 4 |
| 8 | 1.96 km | 33.0° | 1/3 | 1/7 | 1 | 12 |
| 16 | 1.33 km | 27.0° | 1/3 | 5/7 | 0 | 15 |
| 32 | 0.775 km | 18.0° | 0/1 | 6/6 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
