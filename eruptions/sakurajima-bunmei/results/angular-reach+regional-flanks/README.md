# Sakurajima Bunmei (1471–1476), P3 airfall

**Angular Reach + gap and flank thinning** · 115 accepted observations · 1471–1476 CE · P3 fallout · 115 sections including Kurokami and Shirahama

The whole-Earth median map integrates to **0.5454 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.3478 and 0.9113 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 182.1° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 1.529 | 87.0% | 2 | 1.835 |
| Quadrants | 104 | 1.932 | 97.6% | 2 | 0.962 |
| Outer distance band | 23 | 1.155 | 100.0% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0472 km³ (8.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 57.7 km | 73.5° | 1/101 | 0/2 | 1 | 0 |
| 8 | 41 km | 72.0° | 9/91 | 0/2 | 8 | 0 |
| 16 | 27.4 km | 70.5° | 10/68 | 0/2 | 8 | 0 |
| 32 | 17 km | 67.5° | 19/43 | 0/2 | 6 | 3 |
| 64 | 9.57 km | 61.5° | 2/22 | 0/2 | 4 | 0 |
| 128 | 5.46 km | 51.0° | 5/17 | 0/1 | 2 | 0 |
| 256 | 3.04 km | 39.0° | 12/12 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
