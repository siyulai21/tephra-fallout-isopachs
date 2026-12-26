# Aniakchak, 1931 T1

**Steered Phase Shapes** · 58 accepted observations · May 1931 · Preserved T1, T2 and T3 fallout · 56 of 58 sites give minima

The whole-Earth median map integrates to **0.5601 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.502 and 0.8223 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 1 | 0.985 | 100.0% | 56 | 3.456 | 0.576 |
| Quadrants | 1 | 0.821 | 100.0% | 56 | 2.119 | 0.162 |
| Outer distance band | 1 | 1.179 | 100.0% | 14 | 1.283 | 0.793 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 47.0° clockwise from 170.3°. It accounts for **0.0231 km³ (4.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 35.8 km | 12.0° | — | 1/51 | 0 | 0 |
| 4 | 22.1 km | 7.5° | — | 2/49 | 0 | 0 |
| 8 | 15.9 km | 3.0° | — | 3/44 | 0 | 0 |
| 16 | 11.8 km | 358.5° | — | 3/37 | 0 | 0 |
| 32 | 8.29 km | 352.5° | — | 4/21 | 0 | 0 |
| 64 | 4.81 km | 343.5° | — | 7/11 | 0 | 0 |
| 128 | 1.11 km | 334.5° | — | 4/4 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
