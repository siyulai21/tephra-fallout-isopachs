# Novarupta (Katmai), 6–8 June 1912

**Angular Reach + gap and flank thinning** · 83 accepted observations · 6–8 June 1912 · Episodes I–III, island ash and Katmai soil profiles

The whole-Earth median map integrates to **17.09 km³**. The pointwise 25th and 75th percentile surfaces integrate to 10.26 and 29.51 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 66 | 1.625 | 96.7% | 10 | 0.668 |
| Quadrants | 66 | 2.067 | 95.2% | 10 | 1.028 |
| Outer distance band | 20 | 1.655 | 100.0% | 1 | 1.027 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 2 (2) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.343 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 571 km | 105.0° | 2/65 | 0/10 | 0 | 0 |
| 2 | 441 km | 105.0° | 2/60 | 0/8 | 1 | 0 |
| 4 | 312 km | 106.5° | 2/49 | 0/8 | 6 | 0 |
| 8 | 188 km | 106.5° | 6/42 | 0/8 | 7 | 0 |
| 16 | 104 km | 108.0° | 17/33 | 0/8 | 2 | 2 |
| 32 | 62.7 km | 109.5° | 4/8 | 0/7 | 4 | 0 |
| 64 | 39.4 km | 111.0° | 3/6 | 0/7 | 1 | 0 |
| 128 | 25.9 km | 112.5° | 1/3 | 0/5 | 0 | 0 |
| 256 | 17.5 km | 112.5° | 0/2 | 0/3 | 0 | 0 |
| 512 | 11.6 km | 112.5° | 0/1 | 0/2 | 0 | 0 |
| 1024 | 7.19 km | 111.0° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
