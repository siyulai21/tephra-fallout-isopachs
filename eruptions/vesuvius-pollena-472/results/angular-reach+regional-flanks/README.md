# Somma–Vesuvius, Pollena eruption

**Angular Reach + gap and flank thinning** · 123 accepted observations · 5 November 472 CE · Main fallout sequence and late ash

The whole-Earth median map integrates to **0.7901 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.4612 and 1.523 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 222.6° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 37 | 0.603 | 100.0% | 86 | 1.593 |
| Quadrants | 37 | 1.318 | 100.0% | 86 | 1.564 |
| Outer distance band | 10 | 0.941 | 100.0% | 21 | 2.342 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 222.6° clockwise from 105.6°. It accounts for **0.0812 km³ (10.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 89.6 km | 61.5° | 0/37 | 2/75 | 0 | 0 |
| 8 | 64.5 km | 61.5° | 0/37 | 1/69 | 0 | 0 |
| 16 | 41.4 km | 63.0° | 2/35 | 4/60 | 1 | 0 |
| 32 | 22.9 km | 64.5° | 1/9 | 18/33 | 0 | 0 |
| 64 | 10.2 km | 63.0° | 3/4 | 15/16 | 0 | 0 |
| 128 | 4.95 km | 55.5° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
