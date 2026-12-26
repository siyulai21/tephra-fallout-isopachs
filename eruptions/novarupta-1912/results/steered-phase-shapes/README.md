# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 83 accepted observations · 6–8 June 1912 · Episodes I–III, island ash and Katmai soil profiles

The whole-Earth median map integrates to **62.6 km³**. The pointwise 25th and 75th percentile surfaces integrate to 57.56 and 69.72 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 66 | 1.507 | 96.7% | 10 | 1.643 | 0.852 |
| Quadrants | 66 | 1.837 | 93.3% | 10 | 1.577 | 1.182 |
| Outer distance band | 20 | 1.321 | 100.0% | 1 | 0.716 | 0.685 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.766 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.62e+03 km | 114.0° | 0/65 | 0/10 | 0 | 0 |
| 2 | 957 km | 114.0° | 3/60 | 0/8 | 0 | 0 |
| 4 | 579 km | 114.0° | 2/49 | 0/8 | 6 | 0 |
| 8 | 340 km | 114.0° | 5/42 | 0/8 | 6 | 0 |
| 16 | 155 km | 114.0° | 17/33 | 0/8 | 3 | 1 |
| 32 | 78.1 km | 112.5° | 3/8 | 0/7 | 3 | 0 |
| 64 | 49.8 km | 112.5° | 3/6 | 0/7 | 1 | 0 |
| 128 | 32.3 km | 112.5° | 1/3 | 0/5 | 0 | 0 |
| 256 | 20.2 km | 112.5° | 0/2 | 1/3 | 0 | 0 |
| 512 | 11.2 km | 112.5° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.51 km | 112.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
