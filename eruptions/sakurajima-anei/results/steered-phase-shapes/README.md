# Sakurajima An-ei (1779–1782), P2 airfall

**Steered Phase Shapes** · 97 accepted observations · 1779–1782 CE · P2 airfall · 97 sites including the Akechi volume per area range

The whole-Earth median map integrates to **13.7 km³**. The pointwise 25th and 75th percentile surfaces integrate to 12.58 and 14.98 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 83 | 4.068 | 83.4% | 5 | 0.532 | 1.194 |
| Quadrants | 83 | 2.454 | 93.0% | 5 | 0.212 | 1.050 |
| Outer distance band | 17 | 11.056 | 76.5% | 3 | 0.382 | 1.955 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 107.2° clockwise from 202.5°. It accounts for **0.115 km³ (0.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 55.1 km | 70.5° | 2/81 | 0/2 | 1 | 0 |
| 4 | 33.1 km | 78.0° | 1/75 | 0/2 | 0 | 1 |
| 8 | 23 km | 81.0° | 4/67 | 0/1 | 6 | 0 |
| 16 | 16.4 km | 85.5° | 2/40 | — | 12 | 1 |
| 32 | 11.5 km | 91.5° | 4/27 | — | 9 | 1 |
| 64 | 7.67 km | 97.5° | 5/18 | — | 4 | 1 |
| 128 | 4.69 km | 106.5° | 7/11 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
