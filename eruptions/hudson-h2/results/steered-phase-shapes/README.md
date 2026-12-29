> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/hudson-h2/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Hudson H2

**Steered Phase Shapes** · 18 accepted observations · 4,265 ± 65 cal yr BP · All primary H2 fallout across Patagonia, including undivided local ash and pumice beds

**10.02 km³ of bulk fallout** includes 7.68 km³ inside the 2.38 cm isopach and 2.341 km³ (23.4%) in the segmented exponential tail. The extended-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 9.407 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 10.02 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 14.34 km³. The pointwise 25th and 75th percentile surfaces integrate to 6.327 and 52.5 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). The 0.5 cm line encloses only 15/18 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h2) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.466 | 93.8% | 3 | 1.138 | 0.832 |
| Quadrants | 2 | 2.381 | 100.0% | 1 | 1.202 | 2.129 |
| Outer distance band | 1 | 2.155 | 100.0% | 1 | 2.567 | 1.786 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 194.9° clockwise from 167.3°. It accounts for **0.251 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 740 km | 97.5° | 1/10 | 0/3 | 1 | 0 |
| 1 | 622 km | 97.5° | 1/10 | 0/3 | 0 | 0 |
| 2 | 516 km | 97.5° | 0/9 | 0/3 | 0 | 0 |
| 4 | 410 km | 97.5° | 0/8 | 1/2 | 0 | 0 |
| 8 | 303 km | 97.5° | 0/8 | 0/1 | 0 | 1 |
| 16 | 181 km | 97.5° | 1/4 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/hudson-h2/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/hudson-h2/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
