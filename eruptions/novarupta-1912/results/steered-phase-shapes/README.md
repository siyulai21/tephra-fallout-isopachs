# Novarupta (Katmai), 6–8 June 1912

**Steered Phase Shapes** · 108 accepted observations · 6–8 June 1912 · Episodes I–III, Kodiak soils and observed Katmai coast fallout

**33.92 km³ of bulk fallout** includes 20.73 km³ inside the 1.19 cm isopach and 13.2 km³ (38.9%) in the segmented exponential tail. The extended-perimeter screen retains 35 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 32.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 33.92 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 54.48 km³. The pointwise 25th and 75th percentile surfaces integrate to 22.09 and 161.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 81 | 1.608 | 96.4% | 17 | 1.107 | 0.958 |
| Quadrants | 81 | 1.546 | 96.3% | 17 | 1.228 | 0.827 |
| Outer distance band | 23 | 1.160 | 100.0% | 3 | 1.069 | 0.569 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 51.5° clockwise from 247.5°. It accounts for **0.48 km³ (1.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.34e+03 km | 116.0° | 0/80 | 0/17 | 0 | 0 |
| 2 | 871 km | 116.0° | 3/75 | 0/15 | 0 | 0 |
| 4 | 561 km | 115.5° | 3/63 | 0/15 | 7 | 0 |
| 8 | 364 km | 115.5° | 5/55 | 0/15 | 6 | 0 |
| 16 | 187 km | 115.0° | 11/44 | 0/14 | 3 | 2 |
| 32 | 83.9 km | 115.0° | 3/11 | 2/12 | 6 | 0 |
| 64 | 50.4 km | 115.0° | 4/8 | 0/8 | 1 | 0 |
| 128 | 31.9 km | 115.0° | 2/4 | 1/6 | 0 | 0 |
| 256 | 19.5 km | 115.0° | 0/2 | 1/3 | 0 | 0 |
| 512 | 10.6 km | 115.0° | 1/1 | 0/2 | 0 | 0 |
| 1024 | 4.03 km | 115.0° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
