> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/al-madinah-1256/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Al Madinah, Harrat Rahat 1256

**Steered Phase Shapes** · 124 accepted observations · 1256 CE · Composite scoria lapilli and ash fall from the Harrat Rahat fissure

**0.0075 km³ of bulk fallout** includes 0.005464 km³ inside the 3.36 cm isopach and 0.002035 km³ (27.1%) in the segmented exponential tail. The quarter-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.007255 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.0075 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.02312 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.0106 and 0.06375 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#al-madinah-1256) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 110 | 1.239 | 100.0% | 13 | 0.353 | 0.726 |
| Quadrants | 110 | 1.413 | 100.0% | 13 | 0.202 | 0.833 |
| Outer distance band | 24 | 1.025 | 100.0% | 7 | 0.141 | 0.529 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 32.3° clockwise from 326.1°. It accounts for **0.000261 km³ (3.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5.68 km | 243.5° | 2/110 | 0/9 | 0 | 0 |
| 4 | 4.24 km | 245.5° | 6/103 | — | 2 | 1 |
| 8 | 2.98 km | 247.5° | 13/86 | — | 3 | 1 |
| 16 | 2.08 km | 250.5° | 11/53 | — | 5 | 0 |
| 32 | 1.4 km | 95.0° | 10/28 | — | 5 | 0 |
| 64 | 0.854 km | 96.0° | 1/8 | — | 4 | 0 |
| 128 | 0.419 km | 97.0° | 4/5 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/al-madinah-1256/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/al-madinah-1256/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
