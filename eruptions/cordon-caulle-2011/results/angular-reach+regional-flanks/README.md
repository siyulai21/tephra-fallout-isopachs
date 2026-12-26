# Cordón Caulle 2011 eruption

**Angular Reach + gap and flank thinning** · 86 accepted observations · June 2011 · Units I–III · 4 whole sections and 82 minima

The whole-Earth median map integrates to **1.785 km³**. The pointwise 25th and 75th percentile surfaces integrate to 1.082 and 3.273 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 4 | 1.262 | 83.3% | 82 | 1.372 |
| Quadrants | 4 | 2.394 | 83.3% | 82 | 2.943 |
| Outer distance band | 2 | 2.460 | 50.0% | 20 | 2.582 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 129.9° clockwise from 183.2°. It accounts for **0.00664 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 232 km | 106.5° | 0/4 | 1/81 | 0 | 0 |
| 2 | 139 km | 112.5° | 2/4 | 2/70 | 0 | 0 |
| 4 | 89.5 km | 117.0° | 0/2 | 3/53 | 0 | 0 |
| 8 | 61.5 km | 120.0° | 0/2 | 1/38 | 0 | 0 |
| 16 | 43.1 km | 121.5° | 0/1 | 0/18 | 0 | 0 |
| 32 | 30.1 km | 123.0° | 1/1 | 6/9 | 0 | 0 |
| 64 | 20 km | 123.0° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
