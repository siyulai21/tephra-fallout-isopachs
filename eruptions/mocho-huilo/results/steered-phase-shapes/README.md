> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-huilo/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Mocho-Choshuenco, Huilo eruption

**Steered Phase Shapes** · 37 accepted observations · 8,422–7,982 cal yr BP · Main pumice fall, MC9A

**1.893 km³ of bulk fallout** includes 1.4 km³ inside the 22.6 cm isopach and 0.4922 km³ (26.0%) in the segmented exponential tail. The extended-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.797 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.893 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 3.002 km³. The pointwise 25th and 75th percentile surfaces integrate to 1.469 and 9.556 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-huilo) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 1.082 | 97.5% | 0 | — | 0.481 |
| Quadrants | 35 | 1.881 | 100.0% | 0 | — | 1.217 |
| Outer distance band | 10 | 0.773 | 100.0% | 0 | — | 0.261 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 128.9° clockwise from 132.7°. It accounts for **0.23 km³ (12.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 57.6 km | 100.5° | 0/33 | — | 0 | 0 |
| 32 | 43.8 km | 100.5° | 2/22 | — | 1 | 0 |
| 64 | 31.5 km | 100.5° | 0/18 | — | 1 | 0 |
| 128 | 20.9 km | 101.0° | 0/14 | — | 4 | 0 |
| 256 | 11.5 km | 101.0° | 3/4 | — | 0 | 0 |
| 512 | 5.11 km | 101.0° | 0/1 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-huilo/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-huilo/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
