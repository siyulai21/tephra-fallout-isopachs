# Makushin, Driftwood Pumice (Unalaska, Alaska)

**Eruption age** c. 7.9 cal ka BP · **Mapped fallout** Driftwood pumice and scoria (PL, PM, PU) and capping ash (Mcap). [Dating reference](https://doi.org/10.14509/32059)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 66 observations · **0.6347 km³ of bulk fallout** includes 0.3854 km³ inside the 2.38 cm isopach and 0.2493 km³ (39.3%) in the segmented exponential tail. The extended-perimeter screen retains 24 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.6054 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.6347 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/makushin-driftwood-reported.csv) · [Fitting CSV](../../data/inputs/makushin-driftwood-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood) · [Field provenance](../../data/audits/makushin-driftwood/provenance.json) · [Field audit and sensitivity](../../data/audits/makushin-driftwood/README.md)

[Phase observations](../../data/inputs/makushin-driftwood-phases.csv) · [66 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 17 complete, 49 partial

The 128 cm loop contains all three high minima in the two northern valleys. Withholding those valleys and adjacent sections reduces volume from 0.635 to 0.206 km³. The 1 cm loop reaches 153 km NNE over the Bering Sea, far beyond the land survey. The 16 cm line misses seven of sixteen minima. Upper ash is often disturbed or unrecorded. Geographic holdout coverage falls to 67% in the northern block. Extrapolation supplies 39% of volume. Power-law and Weibull continuations each suggest about 4.54 km³. **Limited contour support (extended-perimeter).**

![Makushin, Driftwood Pumice (Unalaska, Alaska) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 66 of 66 accepted records. The largest gap between station bearings spans 57.7° clockwise from 177.7°. It accounts for **0.0113 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 518 cm at the vent. The nearest accepted site is 5.71 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 13 | 1.321 | 91.7% | 49 | 1.361 | 0.638 |
| Quadrants | 13 | 1.172 | 100.0% | 49 | 1.099 | 0.574 |
| Outer distance band | 4 | 0.932 | 100.0% | 10 | 0.716 | 0.334 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood/Joint) | 0.7081 | 37.7% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood/Subtotal) | 0.6744 | 38.6% |
| [PL+PM+PU](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood/PL%2BPM%2BPU) | 0.6744 | 38.6% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-driftwood/Unassigned) | 0.03372 | 18.6% |

All 17 complete sections constrained unassigned fallout. 10 supplied positive differences for the initial shape. The fit adjusted the initial footprint. Only the pooled PL+PM+PU pumice and scoria package has independent support. Capping ash, correlation errors and incomplete preservation can all contribute to the unassigned field. Both blocked and distal errors on measured sections exceed those of the single field.

The soft volume range is 0.3173–1.269 km³, based on the published single field (0.6347 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 13 / 13 | 1.203 | 0.626 |
| Outer quarter | 4 / 4 | 0.892 | 0.334 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.052 | 0.6109 | 4.539 | 4.539 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.348 and 4.35 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
