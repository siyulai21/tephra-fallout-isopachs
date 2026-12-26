# Corbetti, Wendo Koshe Younger Pumice

**Steered Phase Shapes** · 44 accepted observations · 1.2–1.6 ka BP · Wendo Koshe Younger Pumice and its distal ash

The whole-Earth median map integrates to **8.32 km³**. The pointwise 25th and 75th percentile surfaces integrate to 7.308 and 9.721 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 1.852 | 97.5% | 8 | 0.390 | 1.008 |
| Quadrants | 34 | 3.217 | 75.0% | 8 | 0.389 | 1.875 |
| Outer distance band | 9 | 3.442 | 77.8% | 0 | — | 2.096 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 98.6° clockwise from 244.7°. It accounts for **0.517 km³ (6.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 214 km | 91.5° | 1/33 | 0/8 | 0 | 1 |
| 4 | 110 km | 91.5° | 1/31 | 0/8 | 0 | 0 |
| 8 | 59.9 km | 94.5° | 1/30 | 0/8 | 1 | 0 |
| 16 | 40.8 km | 96.0° | 1/29 | 0/8 | 2 | 0 |
| 32 | 30.5 km | 96.0° | 1/23 | 0/6 | 1 | 0 |
| 64 | 22.7 km | 97.5° | 2/16 | 0/2 | 1 | 0 |
| 128 | 15.6 km | 100.5° | 3/10 | 0/2 | 0 | 0 |
| 256 | 8 km | 103.5° | 0/2 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
