# Laacher See (ca. 13 ka), primary airfall

**Angular Reach + gap and flank thinning** · 149 accepted observations · 13,006 ± 9 cal yr BP · Lower, middle and upper Laacher See Tephra airfall

The whole-Earth median map integrates to **18.64 km³**. The pointwise 25th and 75th percentile surfaces integrate to 12.35 and 28.76 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 84/149 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 79 | 1.885 | 97.5% | 9 | 0.678 |
| Quadrants | 79 | 1.813 | 96.6% | 9 | 1.280 |
| Outer distance band | 15 | 1.613 | 86.7% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.234 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 516 km | 66.0° | 11/50 | 1/9 | 3 | 9 |
| 2 | 412 km | 66.0° | 15/37 | 0/8 | 2 | 0 |
| 4 | 319 km | 66.0° | 2/23 | 0/8 | 0 | 3 |
| 8 | 241 km | 67.5° | 3/19 | 0/7 | 2 | 0 |
| 16 | 175 km | 69.0° | 2/15 | 0/6 | 1 | 1 |
| 32 | 122 km | 69.0° | 2/13 | 0/6 | 1 | 1 |
| 64 | 76.9 km | 70.5° | 1/10 | 0/2 | 2 | 0 |
| 128 | 32.6 km | 75.0° | 1/8 | 0/2 | 1 | 0 |
| 256 | 12.1 km | 88.5° | 1/6 | 0/1 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
