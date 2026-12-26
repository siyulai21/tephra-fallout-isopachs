# Sunset Crater, c. 1085

**Angular Reach + gap and flank thinning** · 99 accepted observations · c. 1085 CE · Fissure and central-vent scoria, interbeds and waning ash

The whole-Earth median map integrates to **0.698 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.4704 and 1.253 km³. These describe local uncertainty. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 0.688 | 100.0% | 91 | 1.064 |
| Quadrants | 8 | 0.873 | 100.0% | 91 | 0.894 |
| Outer distance band | 5 | 0.645 | 100.0% | 20 | 0.988 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 49.3° clockwise from 294.5°. It accounts for **0.0664 km³ (9.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 25.9 km | 102.0° | 0/8 | 0/87 | 0 | 0 |
| 16 | 18.8 km | 102.0° | 2/7 | 1/69 | 0 | 0 |
| 32 | 13.3 km | 105.0° | 0/3 | 6/40 | 0 | 0 |
| 64 | 8.89 km | 105.0° | 2/3 | 9/20 | 0 | 0 |
| 128 | 5.1 km | 105.0° | 0/1 | 8/8 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
