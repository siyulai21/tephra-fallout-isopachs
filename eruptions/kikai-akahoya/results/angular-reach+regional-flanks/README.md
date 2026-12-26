# Kikai–Akahoya eruption

**Angular Reach + gap and flank thinning** · 188 accepted observations · 7.3 ka · Plinian fallout, Unit A

The whole-Earth median map integrates to **4.101 km³**. The pointwise 25th and 75th percentile surfaces integrate to 2.926 and 6.013 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 160 | 1.041 | 82.1% | 18 | 1.400 |
| Quadrants | 160 | 1.651 | 83.3% | 18 | 3.503 |
| Outer distance band | 47 | 0.567 | 97.9% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.4° clockwise from 127.4°. It accounts for **0.185 km³ (4.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 192 km | 72.0° | 3/153 | 0/18 | 2 | 0 |
| 4 | 158 km | 70.5° | 6/141 | 0/18 | 2 | 0 |
| 8 | 128 km | 70.5° | 6/123 | 0/18 | 3 | 0 |
| 16 | 101 km | 70.5° | 13/91 | 0/12 | 2 | 0 |
| 32 | 74.7 km | 70.5° | 24/53 | 3/10 | 0 | 0 |
| 64 | 50.6 km | 70.5° | 7/14 | 0/4 | 0 | 0 |
| 128 | 28.6 km | 69.0° | 0/5 | 0/4 | 2 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
