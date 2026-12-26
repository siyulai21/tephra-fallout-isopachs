# Laacher See (ca. 13 ka), primary airfall

**Steered Phase Shapes** · 149 accepted observations · 13,006 ± 9 cal yr BP · Lower, middle and upper Laacher See Tephra airfall

The whole-Earth median map integrates to **41.78 km³**. The pointwise 25th and 75th percentile surfaces integrate to 38.57 and 45.08 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** The 1 cm line encloses only 69/149 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 79 | 1.639 | 95.6% | 9 | 0.947 | 0.931 |
| Quadrants | 79 | 3.139 | 80.1% | 9 | 2.836 | 1.546 |
| Outer distance band | 15 | 1.204 | 100.0% | 0 | — | 0.675 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.977 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 478 km | 63.0° | 16/50 | 1/9 | 1 | 2 |
| 2 | 380 km | 64.5° | 15/37 | 0/8 | 1 | 0 |
| 4 | 318 km | 64.5° | 2/23 | 0/8 | 0 | 3 |
| 8 | 269 km | 64.5° | 2/19 | 0/7 | 2 | 0 |
| 16 | 226 km | 64.5° | 2/15 | 0/6 | 2 | 1 |
| 32 | 184 km | 64.5° | 1/13 | 0/6 | 1 | 2 |
| 64 | 139 km | 63.0° | 1/10 | 0/2 | 3 | 0 |
| 128 | 76.7 km | 60.0° | 1/8 | 0/2 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
