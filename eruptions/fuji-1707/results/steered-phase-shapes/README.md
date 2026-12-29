# Mount Fuji Hōei eruption

**Steered Phase Shapes** · 162 accepted observations · 1707–1708 · Hōei fallout including Tsuya’s acidic and basaltic layers

**0.2186 km³ of bulk fallout** includes 0.1934 km³ inside the 2.38 cm isopach and 0.02521 km³ (11.5%) in the segmented exponential tail. The quarter-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2154 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2186 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.4211 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.2094 and 1.713 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-1707) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 16 | 1.699 | 100.0% | 145 | 0.783 | 1.211 |
| Quadrants | 16 | 2.064 | 92.3% | 145 | 1.193 | 1.660 |
| Outer distance band | 3 | 1.766 | 100.0% | 38 | 0.674 | 1.466 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 247.8° clockwise from 138.3°. It accounts for **0.0178 km³ (8.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 41.6 km | 79.0° | 0/14 | 2/127 | 1 | 0 |
| 8 | 33.7 km | 79.0° | 1/14 | 4/118 | 0 | 0 |
| 16 | 27.1 km | 79.0° | 0/13 | 3/98 | 0 | 0 |
| 32 | 20.7 km | 79.0° | 2/13 | 17/82 | 0 | 0 |
| 64 | 12.5 km | 78.5° | 8/12 | 36/51 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
