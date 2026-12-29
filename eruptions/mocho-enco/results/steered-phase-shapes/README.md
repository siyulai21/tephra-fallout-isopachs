> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-enco/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Mocho-Choshuenco, Enco eruption

**Steered Phase Shapes** · 42 accepted observations · 1,695–1,465 cal yr BP · Sub-Plinian scoria fall, MC15C

**0.5578 km³ of bulk fallout** includes 0.4366 km³ inside the 8 cm isopach and 0.1212 km³ (21.7%) in the segmented exponential tail. The extended-perimeter screen retains 15 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.5345 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.5578 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.9407 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.4169 and 3.496 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-enco) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 41 | 1.446 | 81.9% | 1 | 6.636 | 1.106 |
| Quadrants | 41 | 2.407 | 73.4% | 1 | 1.222 | 2.186 |
| Outer distance band | 11 | 1.203 | 100.0% | 0 | — | 0.721 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 262.9° clockwise from 130.4°. It accounts for **0.116 km³ (20.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 69 km | 115.5° | 1/40 | 0/1 | 0 | 0 |
| 8 | 56.4 km | 115.5° | 1/36 | 0/1 | 1 | 0 |
| 16 | 43 km | 116.0° | 2/23 | 0/1 | 5 | 0 |
| 32 | 31.6 km | 116.0° | 1/12 | 1/1 | 3 | 0 |
| 64 | 20.4 km | 116.0° | 4/8 | 1/1 | 3 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-enco/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mocho-enco/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
