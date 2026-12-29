# Aira caldera-forming eruption

**Steered Phase Shapes** · 252 accepted observations · ca. 30 ka · Ōsumi and later airborne ash including the Jōetsu cores

**263.1 km³ of bulk fallout** includes 144.5 km³ inside the 2.83 cm isopach and 118.7 km³ (45.1%) in the segmented exponential tail. The quarter-perimeter screen retains 33 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 236.4 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 263.1 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 284.3 km³. The pointwise 25th and 75th percentile surfaces integrate to 158.5 and 652.7 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aira-osumi) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 67 | 1.730 | 100.0% | 160 | 0.874 | 1.713 |
| Quadrants | 67 | 2.021 | 94.0% | 160 | 0.825 | 1.638 |
| Outer distance band | 43 | 1.288 | 97.7% | 6 | 0.647 | 0.710 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 20.4° clockwise from 306.1°. It accounts for **3.63 km³ (1.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.16e+03 km | 71.0° | 5/49 | 0/157 | 8 | 2 |
| 8 | 725 km | 74.0° | 13/33 | 3/146 | 2 | 3 |
| 16 | 370 km | 84.5° | 11/13 | 3/134 | 0 | 4 |
| 32 | 203 km | 101.5° | 4/5 | 1/113 | 1 | 0 |
| 64 | 130 km | 109.5° | — | 10/100 | 0 | 0 |
| 128 | 85.2 km | 114.5° | — | 12/76 | 0 | 0 |
| 256 | 52.6 km | 117.0° | — | 8/47 | 0 | 0 |
| 512 | 26 km | 116.5° | — | 16/25 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
