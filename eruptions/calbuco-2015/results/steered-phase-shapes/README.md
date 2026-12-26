# Calbuco 2015 eruption

**Steered Phase Shapes** · 257 accepted observations · 22–23 April 2015 · April fallout · 257 sites including the Bahía Craft T7 interval

The whole-Earth median map integrates to **0.5997 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.5089 and 1.142 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** Steered Phase Shapes has insufficient training support in 1 held-out fold. The 1 cm line encloses only 105/257 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 188 | 1.426 | 97.8% | 8 | 1.668 | 0.763 |
| Quadrants | 7 | 1.128 | 100.0% | 0 | — | 0.682 |
| Outer distance band | 35 | 1.348 | 100.0% | 2 | 1.802 | 0.893 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0209 km³ (3.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 89.3 km | 41.0° | 13/111 | 4/5 | 2 | 9 |
| 2 | 55.8 km | 41.0° | 10/96 | 1/2 | 0 | 6 |
| 4 | 40.4 km | 43.0° | 7/81 | 0/1 | 2 | 0 |
| 8 | 29.2 km | 46.5° | 3/61 | — | 7 | 1 |
| 16 | 19.4 km | 48.5° | 3/39 | — | 2 | 1 |
| 32 | 10.2 km | 50.5° | 2/12 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
