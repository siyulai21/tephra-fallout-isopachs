# Changbaishan (Paektu) Millennium Eruption · Expanded field survey

**Angular Reach + gap and flank thinning** · 152 accepted observations · 946 CE · Expanded airfall from both phases including Atosanupuri

The whole-Earth median map integrates to **41.6 km³**. The pointwise 25th and 75th percentile surfaces integrate to 26.92 and 66.87 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 75 | 1.308 | 97.5% | 34 | 1.271 |
| Quadrants | 75 | 1.463 | 90.0% | 34 | 1.627 |
| Outer distance band | 22 | 1.097 | 100.0% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **0.166 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.85e+03 km | 93.0° | 2/71 | 1/34 | 4 | 1 |
| 2 | 1.24e+03 km | 94.5° | 8/52 | 0/33 | 7 | 2 |
| 4 | 709 km | 97.5° | 17/36 | 1/33 | 2 | 1 |
| 8 | 323 km | 103.5° | 8/20 | 0/27 | 0 | 1 |
| 16 | 156 km | 108.0° | 1/10 | 1/24 | 0 | 3 |
| 32 | 88.1 km | 112.5° | 1/9 | 0/16 | 0 | 1 |
| 64 | 52.7 km | 115.5° | 5/6 | 7/13 | 1 | 1 |
| 128 | 30.8 km | 117.0° | 2/3 | 1/4 | 0 | 2 |
| 256 | 15 km | 118.5° | — | 0/3 | 1 | 0 |
| 512 | 3.85 km | 120.0° | — | 0/2 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
