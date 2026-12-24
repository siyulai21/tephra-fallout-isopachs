# Mount Fuji Hōei eruption

**Angular Reach + gap and flank thinning** · 69 accepted observations · 16 December 1707 · Opening Plinian fall, Unit A

The whole-Earth median map integrates to **0.2434 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.1483 and 0.4248 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 277.7° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.131 | 91.2% | 0 | — |
| Quadrants | 69 | 2.117 | 77.5% | 0 | — |
| Outer distance band | 18 | 1.256 | 100.0% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 4 (4) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 4 (3) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 277.7° clockwise from 114.7°. It accounts for **0.0761 km³ (31.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 103 km | 86.5° | 2/67 | — | 0 | 0 |
| 2 | 61 km | 86.5° | 3/59 | — | 1 | 0 |
| 4 | 35.1 km | 86.5° | 2/48 | — | 2 | 0 |
| 8 | 19.6 km | 86.0° | 10/36 | — | 2 | 0 |
| 16 | 9.74 km | 83.0° | 4/14 | — | 1 | 0 |
| 32 | 4.12 km | 73.5° | 5/7 | — | 0 | 0 |
| 64 | 2.44 km | 75.5° | — | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
