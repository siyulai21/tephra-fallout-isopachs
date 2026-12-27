# Makushin Driftwood

**Steered Phase Shapes** · 66 accepted observations · c. 7.9 cal ka BP · Driftwood pumice and scoria (PL, PM, PU) and capping ash (Mcap)

**0.6347 km³ of bulk fallout** includes 0.3854 km³ inside the 2.38 cm isopach and 0.2493 km³ (39.3%) in the segmented exponential tail. The extended-perimeter screen retains 24 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.6054 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.6347 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.052 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.3476 and 4.349 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 13 | 1.321 | 91.7% | 49 | 1.361 | 0.638 |
| Quadrants | 13 | 1.172 | 100.0% | 49 | 1.099 | 0.574 |
| Outer distance band | 4 | 0.932 | 100.0% | 10 | 0.716 | 0.334 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 57.7° clockwise from 177.7°. It accounts for **0.0113 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 153 km | 25.5° | 0/13 | 0/49 | 0 | 0 |
| 2 | 115 km | 25.0° | 3/12 | 4/45 | 0 | 2 |
| 4 | 73.1 km | 24.5° | 1/8 | 4/32 | 0 | 1 |
| 8 | 45.6 km | 23.5° | 1/5 | 6/23 | 0 | 0 |
| 16 | 31.4 km | 23.0° | 0/2 | 7/16 | 0 | 0 |
| 32 | 22.5 km | 22.5° | 1/2 | 2/8 | 0 | 0 |
| 64 | 15.4 km | 22.0° | 0/1 | 0/4 | 0 | 0 |
| 128 | 9.02 km | 21.0° | — | 0/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
