# Mount St. Helens eruption

**Angular Reach + gap and flank thinning** · 216 accepted observations · 18 May 1980 · May 18 fallout · field survey, lake beds and preserved ash

The whole-Earth median map integrates to **0.797 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.5778 and 1.118 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The 181.9° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 105/216 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 182 | 1.579 | 92.8% | 28 | 1.038 |
| Quadrants | 182 | 3.522 | 59.0% | 28 | 2.411 |
| Outer distance band | 51 | 1.927 | 94.1% | 3 | 0.993 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 5 | 0 (0) | 0 (0) | 3 (2) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 181.9° clockwise from 133.1°. It accounts for **0.0099 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 448 km | 72.5° | 13/89 | 3/18 | 3 | 0 |
| 2 | 298 km | 69.5° | 13/52 | 6/9 | 1 | 0 |
| 4 | 51.6 km | 61.5° | 23/30 | 1/1 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
