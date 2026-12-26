# Aso-4

**Angular Reach + gap and flank thinning** · 119 accepted observations · 86.4 ± 1.1 ka · Aso-4 fallout including the Shirouma trench and two MD179 sediment bounds · 119 sites

The whole-Earth median map integrates to **571.5 km³**. The pointwise 25th and 75th percentile surfaces integrate to 342.8 and 985.7 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.393 | 93.9% | 4 | 1.035 |
| Quadrants | 89 | 1.845 | 93.6% | 4 | 1.923 |
| Outer distance band | 26 | 2.374 | 73.1% | 1 | 4.111 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **36.6 km³ (6.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.61e+03 km | 66.0° | 0/85 | 0/4 | 4 | 0 |
| 2 | 2.52e+03 km | 70.5° | 5/74 | 0/4 | 7 | 4 |
| 4 | 1.61e+03 km | 78.0° | 19/46 | 1/2 | 15 | 3 |
| 8 | 921 km | 94.5° | 14/27 | — | 5 | 3 |
| 16 | 545 km | 123.0° | 0/10 | — | 2 | 0 |
| 32 | 346 km | 144.0° | 1/4 | — | 3 | 0 |
| 64 | 194 km | 166.5° | 0/1 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
