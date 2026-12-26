# Hunga Tonga–Hunga Haʻapai, 15 January 2022

**Steered Phase Shapes** · 62 accepted observations · 15 January 2022 · Airfall · 62 positions including partial stages and a provisional western cap

The whole-Earth median map integrates to **3.124 km³**. The pointwise 25th and 75th percentile surfaces integrate to 2.852 and 3.365 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 13.074 | 80.8% | 6 | 8.948 | 1.683 |
| Quadrants | 51 | 33.364 | 50.0% | 6 | 25.578 | 4.498 |
| Outer distance band | 15 | 0.870 | 100.0% | 0 | — | 0.339 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 147.3° clockwise from 260.1°. It accounts for **0.145 km³ (4.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 228 km | 118.5° | 0/51 | 0/4 | 0 | 0 |
| 2 | 104 km | 106.5° | 18/39 | 0/2 | 5 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
