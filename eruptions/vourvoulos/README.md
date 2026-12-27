# Vourvoulos (Santorini, Greece)

**Eruption age** 126.5 ± 2.9 ka · **Mapped fallout** V-A pumice fall and probable undifferentiated LC21 ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 30 observations · **0.1242 km³ of bulk fallout** includes 0.1086 km³ inside the 6.73 cm isopach and 0.01559 km³ (12.6%) in the segmented exponential tail. The extended-perimeter screen retains 14 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.1224 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1242 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/vourvoulos-reported.csv) · [Fitting CSV](../../data/inputs/vourvoulos-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#vourvoulos) · [Field provenance](../../data/audits/vourvoulos/provenance.json) · [Field audit and sensitivity](../../data/audits/vourvoulos/README.md)

[Phase observations](../../data/inputs/vourvoulos-phases.csv) · [30 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 0 partial

The local rings spread widely east and west across the caldera. Rim outcrops constrain the near field, leaving the width and orientation of the outer marine contours uncertain. **Limited contour support (extended-perimeter).**

![Vourvoulos (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 28 of 30 accepted records. The largest gap between station bearings spans 88.9° clockwise from 15.8°. It accounts for **0.0354 km³ (28.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 452 cm at the vent. The nearest accepted site is 2.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 30 | 1.289 | 100.0% | 0 | — | 1.056 |
| Quadrants | 30 | 1.518 | 100.0% | 0 | — | 1.239 |
| Outer distance band | 8 | 1.035 | 100.0% | 0 | — | 0.809 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#vourvoulos/Joint) | 0.1241 | 12.4% |
| [V-A](https://siyulai21.github.io/tephra-fallout-isopachs/#vourvoulos/V-A) | 0.1241 | 12.4% |

No separate excess map is supported. A subtotal can omit fallout. The V-A pumice field has one eligible positive difference. An uncertain distal correlation alone cannot determine a second footprint.

The soft volume range is 0.06208–0.2483 km³, based on the published single field (0.1242 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 30 / 30 | 1.287 | 0.980 |
| Outer quarter | 8 / 8 | 1.547 | 0.821 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.6898 | 0.1252 | 0.1404 | 0.1404 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.264 and 2.31 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
