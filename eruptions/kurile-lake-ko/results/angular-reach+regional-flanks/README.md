# Kurile Lake KO

**Angular Reach + gap and flank thinning** · 45 accepted observations · 8.40 ± 0.02 cal ka BP · Phreatoplinian ash, Plinian fall, co-ignimbrite ash and undifferentiated distal KO

The whole-Earth median map integrates to **71.23 km³**. The pointwise 25th and 75th percentile surfaces integrate to 33.76 and 158.2 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 37/45 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 40 | 1.550 | 95.2% | 2 | 1.530 |
| Quadrants | 40 | 2.088 | 78.8% | 2 | 3.039 |
| Outer distance band | 11 | 1.311 | 100.0% | 0 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.07 km³ (7.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.22e+03 km | 342.0° | 4/34 | 0/2 | 3 | 0 |
| 2 | 961 km | 342.0° | 9/22 | 0/2 | 1 | 0 |
| 4 | 718 km | 340.5° | 5/15 | 0/2 | 0 | 0 |
| 8 | 508 km | 337.5° | 2/11 | 0/2 | 1 | 0 |
| 16 | 317 km | 334.5° | 0/8 | 0/2 | 1 | 0 |
| 32 | 74.8 km | 309.0° | 0/5 | 0/2 | 3 | 0 |
| 64 | 15.8 km | 285.0° | 1/2 | 0/2 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
