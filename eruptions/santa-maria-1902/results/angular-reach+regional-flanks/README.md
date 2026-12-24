# Santa María, 1902

**Angular Reach + gap and flank thinning** · 73 accepted observations · 1902–1903 · Plinian pumice, alternating sands and late ash

The whole-Earth median map integrates to **6.778 km³**. The pointwise 25th and 75th percentile surfaces integrate to 4.232 and 11.3 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 54/73 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.030 | 89.9% | 32 | 0.324 |
| Quadrants | 35 | 3.176 | 60.3% | 32 | 1.989 |
| Outer distance band | 17 | 1.581 | 94.1% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 61.8° clockwise from 67.0°. It accounts for **0.0169 km³ (0.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 429 km | 295.5° | 2/21 | 0/32 | 1 | 0 |
| 2 | 324 km | 297.0° | 1/18 | 0/32 | 0 | 0 |
| 4 | 235 km | 297.0° | 0/15 | 0/32 | 1 | 0 |
| 8 | 161 km | 297.0° | 1/12 | 0/30 | 2 | 0 |
| 16 | 104 km | 295.5° | 2/12 | 0/25 | 0 | 1 |
| 32 | 60.7 km | 292.5° | 2/10 | 1/21 | 0 | 1 |
| 64 | 30.5 km | 288.0° | 0/6 | 2/17 | 1 | 0 |
| 128 | 13.3 km | 282.0° | 2/3 | 0/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
