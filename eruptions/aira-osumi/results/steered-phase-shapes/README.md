# Aira caldera-forming eruption

**Steered Phase Shapes** · 272 accepted observations · ca. 30 ka · Ōsumi and later airborne ash including the Jōetsu cores

**248.1 km³ of bulk fallout** includes 148.5 km³ inside the 2.83 cm isopach and 99.67 km³ (40.2%) in the segmented exponential tail. The quarter-perimeter screen retains 33 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 226.8 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 248.1 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 275.8 km³. The pointwise 25th and 75th percentile surfaces integrate to 155.4 and 627.2 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aira-osumi) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 82 | 1.775 | 97.4% | 160 | 0.787 | 1.691 |
| Quadrants | 82 | 2.037 | 93.9% | 160 | 0.982 | 1.619 |
| Outer distance band | 51 | 1.350 | 98.0% | 6 | 0.590 | 0.643 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **3.04 km³ (1.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.17e+03 km | 65.5° | 6/64 | 0/157 | 6 | 2 |
| 8 | 794 km | 64.5° | 21/46 | 1/146 | 3 | 3 |
| 16 | 461 km | 65.0° | 13/16 | 3/134 | 0 | 4 |
| 32 | 197 km | 100.0° | 8/8 | 1/113 | 1 | 0 |
| 64 | 126 km | 110.5° | 2/2 | 11/100 | 0 | 0 |
| 128 | 84.7 km | 115.5° | 1/1 | 12/76 | 0 | 0 |
| 256 | 54 km | 117.5° | — | 7/47 | 0 | 0 |
| 512 | 27.6 km | 115.5° | — | 15/25 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
