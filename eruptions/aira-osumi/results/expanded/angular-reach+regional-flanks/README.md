# Aira caldera-forming eruption · Expanded field survey

**Angular Reach + gap and flank thinning** · 197 accepted observations · ca. 30 ka · Ōsumi and later airborne ash · 157 of 197 sites give minima

The whole-Earth median map integrates to **280 km³**. The pointwise 25th and 75th percentile surfaces integrate to 162.6 and 509.1 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 25 | 2.384 | 85.5% | 157 | 1.138 |
| Quadrants | 25 | 2.011 | 87.5% | 157 | 0.945 |
| Outer distance band | 24 | 5.372 | 8.3% | 12 | 3.471 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 3 (2) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **5.58 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.08e+03 km | 72.0° | 1/18 | 0/154 | 2 | 2 |
| 8 | 764 km | 73.5° | 8/13 | 1/143 | 0 | 3 |
| 16 | 462 km | 79.5° | 3/4 | 1/133 | 0 | 4 |
| 32 | 214 km | 91.5° | 3/3 | 1/113 | 0 | 0 |
| 64 | 104 km | 100.5° | — | 12/100 | 0 | 0 |
| 128 | 65.8 km | 103.5° | — | 16/76 | 0 | 0 |
| 256 | 43 km | 105.0° | — | 15/47 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
