# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall

**Angular Reach + gap and flank thinning** · 220 accepted observations · 39.85 ± 0.14 ka · Plinian and co-ignimbrite airfall (Y-5)

The whole-Earth median map integrates to **344.9 km³**. The pointwise 25th and 75th percentile surfaces integrate to 238.2 and 516.4 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 142 | 2.196 | 79.2% | 55 | 1.098 |
| Quadrants | 142 | 2.466 | 89.5% | 55 | 2.199 |
| Outer distance band | 51 | 1.444 | 96.1% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 3 (3) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.4° clockwise from 263.1°. It accounts for **5.19 km³ (1.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.35e+03 km | 61.5° | 11/119 | 0/55 | 12 | 0 |
| 4 | 1.78e+03 km | 64.5° | 24/83 | 1/54 | 7 | 0 |
| 8 | 1.2e+03 km | 67.5° | 20/63 | 1/51 | 7 | 2 |
| 16 | 471 km | 76.5° | 12/36 | 1/44 | 5 | 3 |
| 32 | 80.7 km | 238.5° | 5/22 | 4/36 | 4 | 0 |
| 64 | 39.7 km | 249.0° | 14/14 | 13/19 | 0 | 0 |
| 128 | 24.3 km | 78.0° | 1/1 | 3/7 | 0 | 0 |
| 256 | 16.1 km | 76.5° | — | 1/5 | 0 | 0 |
| 512 | 10.2 km | 73.5° | — | 2/4 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
