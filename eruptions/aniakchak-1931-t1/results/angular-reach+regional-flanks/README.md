# Aniakchak, 1931 T1

**Angular Reach + gap and flank thinning** · 37 accepted observations · May 1931 · Opening magmatic fall, unit T1

The whole-Earth median map integrates to **0.0487 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.02741 and 0.09777 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 1 cm line encloses only 33/37 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.917 | 92.9% | 6 | 1.122 |
| Quadrants | 24 | 2.660 | 75.0% | 6 | 2.121 |
| Outer distance band | 4 | 1.750 | 75.0% | 5 | 2.388 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 53.1° clockwise from 164.2°. It accounts for **0.00127 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25 km | 0.0° | 1/23 | 2/6 | 1 | 0 |
| 2 | 20 km | 358.5° | 1/22 | 0/2 | 0 | 1 |
| 4 | 15.8 km | 358.5° | 0/17 | 0/2 | 3 | 2 |
| 8 | 12 km | 358.5° | 0/13 | — | 7 | 2 |
| 16 | 8.4 km | 357.0° | 5/10 | — | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
