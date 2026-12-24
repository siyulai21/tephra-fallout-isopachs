# Tajogaite eruption, La Palma · Expanded field survey

**Angular Reach + gap and flank thinning** · 285 accepted observations · 19 September–13 December 2021 · Ash and lapilli at 285 sites · three additional sections

The whole-Earth median map integrates to **0.06897 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.02918 and 0.2071 km³. These describe local uncertainty. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 263 | 1.089 | 98.8% | 21 | 0.279 |
| Quadrants | 263 | 1.221 | 95.9% | 21 | 0.402 |
| Outer distance band | 72 | 1.431 | 95.8% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 13.3° clockwise from 273.3°. It accounts for **0.00211 km³ (3.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17 km | 210.0° | 8/234 | 0/20 | 23 | 0 |
| 2 | 10 km | 216.0° | 28/207 | 0/17 | 4 | 0 |
| 4 | 5.86 km | 217.5° | 31/175 | 0/15 | 2 | 0 |
| 8 | 3.58 km | 219.0° | 34/138 | 0/12 | 1 | 0 |
| 16 | 2.13 km | 220.5° | 45/89 | 0/9 | 0 | 0 |
| 32 | 0.703 km | 220.5° | 40/43 | 3/3 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
