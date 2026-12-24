# Calbuco 2015 eruption

**Angular Reach + gap and flank thinning** · 205 accepted observations · 22–23 April 2015 · Combined airfall from the first two pulses

The whole-Earth median map integrates to **0.4199 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.2549 and 0.7491 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 239.0° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 63/205 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 137 | 1.513 | 98.1% | 7 | 1.962 |
| Quadrants | 137 | 2.014 | 86.5% | 7 | 3.544 |
| Outer distance band | 31 | 1.968 | 83.9% | 1 | 0.836 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 3 (3) | 0 (0) | 1 (1) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0202 km³ (4.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 73.5 km | 43.0° | 11/66 | 4/4 | 3 | 9 |
| 2 | 50.2 km | 43.5° | 6/57 | 1/1 | 1 | 6 |
| 4 | 35.5 km | 44.0° | 2/46 | — | 0 | 0 |
| 8 | 25.2 km | 44.0° | 4/33 | — | 1 | 1 |
| 16 | 17.6 km | 44.0° | 4/18 | — | 0 | 1 |
| 32 | 11.9 km | 43.5° | 0/3 | — | 0 | 0 |
| 64 | 7.49 km | 43.0° | — | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
