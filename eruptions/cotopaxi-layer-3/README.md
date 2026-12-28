# Cotopaxi Layer 3 (Ecuador)

**Eruption age** 820 ± 80 yr BP · **Mapped fallout** Entire Layer 3 pumice fall including the upper lithic-rich bed. [Dating reference](https://doi.org/10.1029/2021GC009991)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#cotopaxi-layer-3/Single) · **0.6252 km³** · 18 sections, including 18 complete logs and 0 lower bounds. The segmented exponential beyond 26.9 cm contributes 36.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 18 / 18 | 0.630 | 0.630 |
| Outer quarter · measured | 0 / 5 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#cotopaxi-layer-3/Survey) · Entire Layer 3 pumice fall including the upper lithic-rich bed

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 18 observations · **0.6253 km³ of bulk fallout** includes 0.3998 km³ inside the 26.9 cm isopach and 0.2255 km³ (36.1%) in the segmented exponential tail. The extended-perimeter screen retains 9 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.554 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.6253 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cotopaxi-layer-3-reported.csv) · [Fitting CSV](../../data/inputs/cotopaxi-layer-3-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cotopaxi-layer-3) · [Field provenance](../../data/audits/cotopaxi-layer-3/provenance.json) · [Field audit and sensitivity](../../data/audits/cotopaxi-layer-3/README.md)

[Phase observations](../../data/inputs/cotopaxi-layer-3-phases.csv) · [18 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 18 complete, 0 partial

The elongated western lobe closes tightly east of the vent. The 16 cm and 32 cm tips extend well beyond the thickest sampled zone. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter).**

![Cotopaxi Layer 3 (Ecuador) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 16 cm outer contour encloses 18 of 18 accepted records. The largest gap between station bearings spans 286.6° clockwise from 312.2°. It accounts for **0.0629 km³ (10.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 233 cm at the vent. The nearest accepted site is 8.05 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 1.145 | 100.0% | 0 | — | 0.700 |
| Quadrants | 18 | 1.377 | 100.0% | 0 | — | 0.701 |
| Outer distance band | 5 | 1.170 | 100.0% | 0 | — | 0.638 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.5573 | 0.557 | 7.448 | 0.5179 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.343 and 1.27 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
