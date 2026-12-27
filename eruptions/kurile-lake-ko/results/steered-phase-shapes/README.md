# Kurile Lake KO

**Steered Phase Shapes** · 57 accepted observations · 8.40 ± 0.02 cal ka BP · Kurile Lake airfall · 57 sites including eight on Paramushir

**46.04 km³ of bulk fallout** includes 20.35 km³ inside the 4.76 cm isopach and 25.68 km³ (55.8%) in the segmented exponential tail. The quarter-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 41.82 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 46.04 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 96 km³. The pointwise 25th and 75th percentile surfaces integrate to 45.78 and 234.5 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. The 0.5 cm line encloses only 49/57 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 48 | 2.276 | 83.4% | 5 | 1.219 | 1.533 |
| Quadrants | 48 | 2.160 | 93.8% | 5 | 1.457 | 2.327 |
| Outer distance band | 13 | 1.714 | 69.2% | 0 | — | 1.026 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.25 km³ (11.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.13e+03 km | 354.0° | 5/45 | 0/4 | 1 | 0 |
| 1 | 880 km | 353.0° | 24/42 | 0/4 | 0 | 1 |
| 2 | 662 km | 351.5° | 12/30 | 0/4 | 0 | 0 |
| 4 | 458 km | 348.5° | 5/23 | 0/3 | 0 | 1 |
| 8 | 248 km | 345.5° | 2/18 | 1/3 | 2 | 0 |
| 16 | 115 km | 342.5° | 0/8 | 0/2 | 0 | 0 |
| 32 | 41.1 km | 340.5° | 1/5 | 0/2 | 2 | 0 |
| 64 | 15.1 km | 340.0° | 1/2 | 0/2 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
