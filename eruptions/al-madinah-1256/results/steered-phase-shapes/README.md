# Al Madinah, Harrat Rahat 1256

**Steered Phase Shapes** · 124 accepted observations · 1256 CE · Composite scoria lapilli and ash fall from the Harrat Rahat fissure

The whole-Earth median map integrates to **0.02462 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.02258 and 0.02621 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 110 | 1.491 | 91.7% | 13 | 0.401 | 0.730 |
| Quadrants | 110 | 1.803 | 86.5% | 13 | 0.279 | 0.833 |
| Outer distance band | 24 | 0.998 | 100.0% | 7 | 0.107 | 0.528 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 32.3° clockwise from 326.1°. It accounts for **0.00077 km³ (3.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6.71 km | 243.0° | 0/110 | 0/9 | 0 | 0 |
| 4 | 4.21 km | 246.0° | 7/103 | — | 2 | 1 |
| 8 | 2.97 km | 247.5° | 13/86 | — | 3 | 1 |
| 16 | 2.08 km | 250.5° | 11/53 | — | 5 | 0 |
| 32 | 1.41 km | 94.5° | 10/28 | — | 5 | 0 |
| 64 | 0.86 km | 96.0° | 1/8 | — | 4 | 0 |
| 128 | 0.362 km | 97.5° | 4/5 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
