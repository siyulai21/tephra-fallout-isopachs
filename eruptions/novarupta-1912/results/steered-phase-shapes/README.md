> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/novarupta-1912/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 110 accepted observations · 6–8 June 1912 · Episodes I–III, Kodiak soils and observed Katmai coast fallout

**35.23 km³ of bulk fallout** includes 21.22 km³ inside the 1.19 cm isopach and 14.01 km³ (39.8%) in the segmented exponential tail. The extended-perimeter screen retains 35 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 33.46 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 35.23 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 57.88 km³. The pointwise 25th and 75th percentile surfaces integrate to 22.95 and 176.5 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 81 | 1.605 | 96.4% | 18 | 1.088 | 0.960 |
| Quadrants | 81 | 1.531 | 96.3% | 18 | 1.220 | 0.841 |
| Outer distance band | 23 | 1.151 | 100.0% | 3 | 1.051 | 0.568 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 47.8° clockwise from 247.5°. It accounts for **0.482 km³ (1.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.39e+03 km | 116.0° | 0/80 | 0/18 | 0 | 0 |
| 2 | 896 km | 115.5° | 2/75 | 1/16 | 0 | 0 |
| 4 | 570 km | 115.5° | 3/63 | 0/15 | 7 | 0 |
| 8 | 369 km | 115.5° | 5/55 | 0/15 | 6 | 0 |
| 16 | 190 km | 115.0° | 8/44 | 0/14 | 3 | 2 |
| 32 | 84.6 km | 114.5° | 3/11 | 2/12 | 6 | 0 |
| 64 | 51 km | 114.5° | 4/8 | 0/8 | 1 | 0 |
| 128 | 32.3 km | 115.0° | 2/4 | 1/6 | 0 | 0 |
| 256 | 19.8 km | 115.0° | 0/2 | 1/3 | 0 | 0 |
| 512 | 10.8 km | 115.0° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.09 km | 114.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/novarupta-1912/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/novarupta-1912/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
