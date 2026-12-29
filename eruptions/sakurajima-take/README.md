# Sakurajima, Take (P5), southern Kyushu

**Eruption age** 4.8 cal ka BP · **Mapped fallout** All Take pumice and ash fall from Kitadake, including fallout between pyroclastic currents. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-take/Single) · **0.4178 km³** · 21 sections, including 19 complete logs and 2 lower bounds. The segmented exponential beyond 22.6 cm contributes 40.4%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 17 / 17 | 0.926 | 0.929 |
| Spatial blocks · minimum | 2 / 2 | 0.039 | 0.039 |
| Spatial blocks · range | 1 / 1 | 7.599 | 7.973 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 4 / 4 | 0.526 | 0.681 |
| Outer quarter · range | 1 / 1 | 2.735 | 2.864 |
| Outer quarter · upper | 1 / 1 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

All Take pumice and ash fall from Kitadake, including fallout between pyroclastic currents

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 21 observations · **0.4095 km³ of bulk fallout** includes 0.2303 km³ inside the 22.6 cm isopach and 0.1792 km³ (43.8%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3698 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4095 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-take-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-take-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-take) · [Field provenance](../../data/audits/sakurajima-take/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-take/README.md)

[Phase observations](../../data/inputs/sakurajima-take-phases.csv) · [21 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 19 complete, 2 partial

Six nested survey lines close around Kitadake. At 256 cm the loop includes T10 but misses the 370 cm exposure. The 16 cm line misses the 20–25 cm excavation at 19.5 km ENE. The 8 cm line reaches 36 km toward 030°, across the bay beyond any thickness station. Field mapping suggests NW transport. Dropping the eastern range cuts Single from 0.418 to 0.231 km³. The 185° southern gap accounts for 4% of survey volume. Distal continuation supplies 44% of survey volume and 40% of Single. **Sparse training data required radial predictions in 1 held-out fold.**

The 8 cm outer contour encloses 20 of 21 accepted records. The largest gap between station bearings spans 184.8° clockwise from 112.4°. It accounts for **0.0164 km³ (4.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 359 cm at the vent. The nearest accepted site is 1.58 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.379 | 100.0% | 2 | 0.542 | 1.013 |
| Quadrants | 17 | 1.459 | 100.0% | 2 | 0.430 | 0.705 |
| Outer distance band | 4 | 0.959 | 100.0% | 0 | — | 0.489 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.6802 | 0.3712 | 55.35 | 0.3642 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.282 and 2.72 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
