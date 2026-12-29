> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kikai-akahoya/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Kikai–Akahoya eruption

**Steered Phase Shapes** · 189 accepted observations · 7.3 ka · Opening Plinian fall, Unit A, including the Yanagisako host limit

**5.106 km³ of bulk fallout** includes 4.357 km³ inside the 2 cm isopach and 0.7487 km³ (14.7%) in the segmented exponential tail. The extended-perimeter screen retains 27 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.062 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 5.106 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 7.145 km³. The pointwise 25th and 75th percentile surfaces integrate to 3.881 and 18.23 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kikai-akahoya) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 160 | 0.735 | 98.3% | 18 | 1.001 | 0.523 |
| Quadrants | 160 | 1.665 | 99.8% | 18 | 1.413 | 1.134 |
| Outer distance band | 47 | 0.454 | 100.0% | 0 | — | 0.257 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.4° clockwise from 127.4°. It accounts for **0.252 km³ (4.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 234 km | 68.5° | 1/153 | 0/18 | 4 | 0 |
| 4 | 172 km | 68.5° | 7/141 | 0/18 | 3 | 0 |
| 8 | 136 km | 68.5° | 6/123 | 0/18 | 3 | 0 |
| 16 | 109 km | 68.5° | 5/91 | 0/12 | 4 | 0 |
| 32 | 83.6 km | 68.5° | 3/53 | 0/10 | 1 | 0 |
| 64 | 56.5 km | 67.5° | 5/14 | 0/4 | 0 | 0 |
| 128 | 20.9 km | 67.5° | 0/5 | 0/4 | 2 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kikai-akahoya/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kikai-akahoya/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
