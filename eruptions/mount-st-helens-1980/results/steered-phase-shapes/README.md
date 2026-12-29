> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mount-st-helens-1980/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Mount St. Helens eruption

**Steered Phase Shapes** · 288 accepted observations · 18 May 1980 · May 18 fallout including conditional Goat Rocks and Paradise Falls minima

**0.9111 km³ of bulk fallout** includes 0.8535 km³ inside the 0.0186 cm isopach and 0.05763 km³ (6.3%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.8994 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.9111 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.9228 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.6896 and 1.408 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). The 0.5 cm line encloses only 203/288 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mount-st-helens-1980) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 183 | 1.663 | 93.0% | 94 | 1.014 | 0.997 |
| Quadrants | 183 | 2.538 | 93.6% | 94 | 1.790 | 3.067 |
| Outer distance band | 59 | 2.474 | 74.6% | 10 | 1.451 | 1.772 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 3 (3) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 2 (2) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 181.9° clockwise from 133.1°. It accounts for **0.0164 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 530 km | 74.0° | 6/111 | 5/88 | 2 | 3 |
| 1 | 423 km | 72.0° | 11/90 | 10/75 | 6 | 0 |
| 2 | 316 km | 68.5° | 7/52 | 11/39 | 14 | 2 |
| 4 | 63 km | 65.5° | 7/30 | 8/11 | 5 | 0 |
| 8 | 3.58 km | 70.0° | 11/11 | 4/4 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mount-st-helens-1980/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mount-st-helens-1980/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
