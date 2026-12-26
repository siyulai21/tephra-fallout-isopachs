# Aso-4

**Angular Reach + gap and flank thinning** · 121 accepted observations · 86.4 ± 1.1 ka · Aso-4 fallout including opening 4X pumice, the Shirouma trench and two MD179 sediment bounds · 121 sites

The whole-Earth median map integrates to **576.9 km³**. The pointwise 25th and 75th percentile surfaces integrate to 344.3 and 1000 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.395 | 95.4% | 6 | 1.060 |
| Quadrants | 89 | 1.814 | 93.6% | 6 | 1.135 |
| Outer distance band | 26 | 2.381 | 73.1% | 1 | 4.061 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **36.3 km³ (6.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.62e+03 km | 66.0° | 0/85 | 0/6 | 4 | 0 |
| 2 | 2.51e+03 km | 70.5° | 5/74 | 0/6 | 7 | 4 |
| 4 | 1.6e+03 km | 78.0° | 19/46 | 1/4 | 15 | 3 |
| 8 | 937 km | 93.0° | 14/27 | 0/2 | 6 | 3 |
| 16 | 559 km | 121.5° | 0/10 | 0/2 | 2 | 0 |
| 32 | 356 km | 142.5° | 1/4 | 0/2 | 3 | 0 |
| 64 | 202 km | 162.0° | 0/1 | 0/1 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
