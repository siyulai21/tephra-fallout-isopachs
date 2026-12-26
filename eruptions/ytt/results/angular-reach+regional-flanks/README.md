# YTT

**Angular Reach + gap and flank thinning** · 109 accepted observations · 73.88 ± 0.32 ka · Primary YTT airfall

The whole-Earth median map integrates to **1718 km³**. The pointwise 25th and 75th percentile surfaces integrate to 1051 and 2846 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 98/109 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.845 | 87.6% | 3 | 0.935 |
| Quadrants | 69 | 1.940 | 98.8% | 3 | 1.274 |
| Outer distance band | 7 | 2.300 | 57.1% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **250 km³ (14.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.63e+03 km | 310.5° | 0/67 | 0/3 | 0 | 1 |
| 2 | 2.92e+03 km | 310.5° | 7/66 | 0/3 | 1 | 3 |
| 4 | 2.29e+03 km | 309.0° | 26/52 | 1/3 | 4 | 5 |
| 8 | 1.72e+03 km | 309.0° | 18/33 | 0/2 | 6 | 2 |
| 16 | 1.21e+03 km | 309.0° | 5/11 | 0/2 | 3 | 2 |
| 32 | 754 km | 310.5° | 0/1 | 0/2 | 4 | 2 |
| 64 | 430 km | 312.0° | — | 0/1 | 0 | 0 |
| 128 | 239 km | 316.5° | — | 0/1 | 0 | 0 |
| 256 | 91.9 km | 331.5° | — | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
