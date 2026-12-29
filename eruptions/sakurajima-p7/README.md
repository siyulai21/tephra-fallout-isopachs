# Sakurajima, Takatoge 2 (P7), southern Kyushu

**Eruption age** c. 5,800 cal yr BP · **Mapped fallout** P7 (Sz-Tk2) complete local pumice and ash fall across all subunits. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p7/Single) · **0.4259 km³** · 34 sections, including 33 complete logs and 1 lower bound. The segmented exponential beyond 3.36 cm contributes 16.5%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 31 / 31 | 1.086 | 1.090 |
| Spatial blocks · minimum | 1 / 1 | 0.000 | 0.000 |
| Spatial blocks · range | 2 / 2 | 1.005 | 0.967 |
| Outer quarter · measured | 8 / 8 | 0.761 | 1.593 |
| Outer quarter · range | 1 / 1 | 0.620 | 0.192 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P7 (Sz-Tk2) complete local pumice and ash fall across all subunits

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 34 observations · **0.4233 km³ of bulk fallout** includes 0.3531 km³ inside the 3.36 cm isopach and 0.07024 km³ (16.6%) in the segmented exponential tail. The extended-perimeter screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4122 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4233 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p7-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p7-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p7) · [Field provenance](../../data/audits/sakurajima-p7/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p7/README.md)

[Phase observations](../../data/inputs/sakurajima-p7-phases.csv) · [34 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 33 complete, 1 partial

Seven nested survey contours extend almost due east from Kitadake across the bay. The 64 cm loop misses four of five thick measurements, including the 250 cm Fukaminato column. The 8 cm loop misses 17 cm south of the axis at mark 57. The footprint extends beyond the eastern stations and through a 261° gap across the west. The tail contributes 16.6% of the surveyed volume. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter).**

The 2 cm outer contour encloses 31 of 34 accepted records. The largest gap between station bearings spans 261.3° clockwise from 145.0°. It accounts for **0.0719 km³ (17.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 414 cm at the vent. The nearest accepted site is 2.74 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 31 | 1.857 | 84.5% | 1 | 0.683 | 1.116 |
| Quadrants | 31 | 1.694 | 91.7% | 1 | 0.693 | 0.987 |
| Outer distance band | 8 | 1.655 | 100.0% | 0 | — | 1.201 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.7575 | 0.4212 | 0.8563 | 0.4078 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.331 and 2.47 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
