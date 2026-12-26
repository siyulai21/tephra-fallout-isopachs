# Tajogaite eruption, La Palma

**Steered Phase Shapes** · 285 accepted observations · 19 September–13 December 2021 · Ash and lapilli at 285 sites · three additional sections

The whole-Earth median map integrates to **0.1534 km³**. The pointwise 25th and 75th percentile surfaces integrate to 0.1437 and 0.1603 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

**Check before use.** The 1 cm line encloses only 249/285 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 263 | 1.085 | 94.9% | 21 | 0.210 | 0.528 |
| Quadrants | 263 | 1.166 | 95.4% | 21 | 0.325 | 0.549 |
| Outer distance band | 72 | 1.507 | 90.3% | 0 | — | 0.748 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 13.3° clockwise from 273.3°. It accounts for **0.00389 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.4 km | 213.0° | 20/234 | 0/20 | 13 | 0 |
| 2 | 10.1 km | 217.5° | 29/207 | 0/17 | 1 | 0 |
| 4 | 6.38 km | 222.0° | 30/175 | 0/15 | 2 | 0 |
| 8 | 4.73 km | 223.5° | 21/138 | 0/12 | 2 | 0 |
| 16 | 3.57 km | 226.5° | 10/89 | 0/9 | 6 | 0 |
| 32 | 2.55 km | 228.0° | 5/43 | 0/3 | 7 | 0 |
| 64 | 1.56 km | 231.0° | 12/23 | 0/1 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
