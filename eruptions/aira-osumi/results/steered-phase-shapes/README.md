> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/aira-osumi/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Aira caldera-forming eruption

**Steered Phase Shapes** · 277 accepted observations · ca. 30 ka · Ōsumi and later airborne ash including the Jōetsu cores

**243.7 km³ of bulk fallout** includes 144.9 km³ inside the 2.83 cm isopach and 98.75 km³ (40.5%) in the segmented exponential tail. The quarter-perimeter screen retains 33 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 222.8 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 243.7 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 272.5 km³. The pointwise 25th and 75th percentile surfaces integrate to 153.7 and 622 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aira-osumi) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 85 | 1.746 | 97.5% | 162 | 0.805 | 1.612 |
| Quadrants | 85 | 1.983 | 93.6% | 162 | 0.844 | 1.485 |
| Outer distance band | 52 | 1.316 | 98.1% | 7 | 0.540 | 0.628 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **3.06 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.15e+03 km | 64.0° | 6/67 | 0/158 | 5 | 2 |
| 8 | 775 km | 63.0° | 21/47 | 1/147 | 4 | 3 |
| 16 | 448 km | 64.0° | 13/16 | 2/135 | 0 | 4 |
| 32 | 195 km | 100.0° | 8/8 | 1/114 | 1 | 0 |
| 64 | 126 km | 110.5° | 2/2 | 11/101 | 0 | 0 |
| 128 | 84.6 km | 115.0° | 1/1 | 12/77 | 0 | 0 |
| 256 | 54.1 km | 117.5° | — | 7/48 | 0 | 0 |
| 512 | 27.8 km | 116.0° | — | 15/25 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/aira-osumi/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/aira-osumi/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
