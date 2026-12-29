> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/vesuvius-pollena-472/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Somma–Vesuvius, Pollena eruption

**Steered Phase Shapes** · 127 accepted observations · 5 November 472 CE · Main fallout sequence and late ash including the distal Italian sections

**0.8552 km³ of bulk fallout** includes 0.5693 km³ inside the 9.51 cm isopach and 0.2859 km³ (33.4%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.7653 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.8552 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.075 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.5921 and 2.815 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-pollena-472) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 37 | 0.515 | 100.0% | 89 | 1.613 | 0.305 |
| Quadrants | 37 | 1.412 | 98.6% | 89 | 0.954 | 0.611 |
| Outer distance band | 10 | 0.825 | 100.0% | 21 | 3.614 | 0.582 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 222.6° clockwise from 105.6°. It accounts for **0.0647 km³ (7.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 134 km | 70.0° | 0/37 | 2/88 | 0 | 0 |
| 4 | 109 km | 70.0° | 0/37 | 2/77 | 0 | 0 |
| 8 | 87.3 km | 69.5° | 0/37 | 0/71 | 0 | 0 |
| 16 | 66 km | 69.5° | 0/35 | 3/61 | 1 | 0 |
| 32 | 42.8 km | 69.0° | 1/9 | 16/33 | 3 | 0 |
| 64 | 10.5 km | 67.0° | 3/4 | 14/16 | 1 | 0 |
| 128 | 5.54 km | 65.0° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/vesuvius-pollena-472/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/vesuvius-pollena-472/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
