# Askja eruption

**Angular Reach + gap and flank thinning** · 136 accepted observations · 29 March 1875 · Plinian pumice fall, layer D

The whole-Earth median map integrates to **0.3654 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.2903 and 0.4932 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 134 | 1.440 | 87.7% | 1 | 2.651 |
| Quadrants | 134 | 2.711 | 59.0% | 1 | 1.707 |
| Outer distance band | 34 | 0.974 | 100.0% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 1 (1) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 3 (3) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 88.4° clockwise from 139.5°. It accounts for **0.00923 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 181 km | 82.5° | 2/122 | 0/1 | 8 | 0 |
| 2 | 126 km | 82.5° | 7/110 | 0/1 | 6 | 0 |
| 4 | 87.9 km | 82.5° | 7/91 | 0/1 | 4 | 0 |
| 8 | 56.2 km | 82.5° | 13/73 | 0/1 | 6 | 0 |
| 16 | 29.7 km | 82.5° | 7/41 | 0/1 | 7 | 0 |
| 32 | 12.1 km | 84.0° | 5/20 | 0/1 | 5 | 0 |
| 64 | 3.27 km | 88.5° | 4/16 | 0/1 | 1 | 0 |
| 128 | 2.07 km | 91.5° | 1/8 | 0/1 | 1 | 0 |
| 256 | 1.4 km | 93.0° | 3/6 | — | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
