# Shikotsu caldera-forming eruption

**Angular Reach + gap and flank thinning** · 292 accepted observations · ca. 45–46 ka · Spfa-1 pumice and ash fallout

The whole-Earth median map integrates to **181.4 km³**. The pointwise 25th and 75th percentile surfaces integrate to 112.1 and 302.9 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 238 | 1.317 | 95.6% | 41 | 1.848 |
| Quadrants | 238 | 1.736 | 98.2% | 41 | 1.005 |
| Outer distance band | 67 | 1.763 | 94.0% | 1 | 4.937 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 72.2° clockwise from 209.2°. It accounts for **1.1 km³ (0.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 969 km | 114.0° | 3/223 | 1/41 | 7 | 0 |
| 16 | 627 km | 112.5° | 7/183 | 0/40 | 33 | 1 |
| 32 | 324 km | 112.5° | 2/147 | 0/38 | 44 | 2 |
| 64 | 142 km | 112.5° | 5/104 | 0/37 | 11 | 0 |
| 128 | 77.7 km | 112.5° | 30/85 | 4/27 | 10 | 0 |
| 256 | 46.6 km | 111.0° | 34/51 | 8/18 | 0 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
