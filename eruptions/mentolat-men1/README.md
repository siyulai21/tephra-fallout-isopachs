# Mentolat MEN1 (Patagonia, Chile)

**Eruption age** 7.69 cal ka BP · **Mapped fallout** Whole MEN1 primary fall, including the graded pumice and scoria where preserved. [Dating reference](https://doi.org/10.5027/andgeoV43n1-a01)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **6.431 km³ of bulk fallout** includes 4.274 km³ inside the 1.68 cm isopach and 2.156 km³ (33.5%) in the segmented exponential tail. The extended-perimeter screen retains 9 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.754 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.431 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/mentolat-men1-reported.csv) · [Fitting CSV](../../data/inputs/mentolat-men1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mentolat-men1) · [Field provenance](../../data/audits/mentolat-men1/provenance.json) · [Field audit and sensitivity](../../data/audits/mentolat-men1/README.md)

[Phase observations](../../data/inputs/mentolat-men1-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 1 partial

The narrow proximal nest broadens southeast. The long axis passes east of the southern cluster. The half-centimetre line continues well beyond the measured transects. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter).**

![Mentolat MEN1 (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 16 of 17 accepted records. The largest gap between station bearings spans 267.0° clockwise from 172.8°. It accounts for **1.01 km³ (15.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 14.7 cm at the vent. The nearest accepted site is 54 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.143 | 100.0% | 0 | — | 0.815 |
| Quadrants | 15 | 2.585 | 91.7% | 0 | — | 2.395 |
| Outer distance band | 5 | 0.729 | 100.0% | 0 | — | 0.353 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 6.05 | 5.783 | 24.09 | 5.408 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3.35 and 14.9 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
