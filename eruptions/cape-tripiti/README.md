# Cape Tripiti (Santorini, Greece)

**Eruption age** ca. 27.5 ka BP · **Mapped fallout** Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti/Single) · **1.778 km³** · 8 sections, including 6 complete logs and 2 lower bounds. The segmented exponential beyond 3.58 cm contributes 56.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 0 / 6 | — | — |
| Spatial blocks · minimum | 0 / 2 | — | — |
| Outer quarter · measured | 0 / 2 | — | — |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti/Survey) · Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4)

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 8 observations · **1.671 km³ of bulk fallout** includes 0.7248 km³ inside the 3.36 cm isopach and 0.9466 km³ (56.6%) in the segmented exponential tail. The sparse-brackets screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.582 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.671 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cape-tripiti-reported.csv) · [Fitting CSV](../../data/inputs/cape-tripiti-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti) · [Field provenance](../../data/audits/cape-tripiti/provenance.json) · [Field audit and sensitivity](../../data/audits/cape-tripiti/README.md)

[Phase observations](../../data/inputs/cape-tripiti-phases.csv) · [8 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 6 complete, 2 partial

The small central loops open east across the Aegean. Eight sites constrain the entire field. The large offshore area between the 4 and 2 cm lines is particularly uncertain. **Sparse training data required radial predictions in 6 held-out folds. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Cape Tripiti (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 8 of 8 accepted records. The largest gap between station bearings spans 131.3° clockwise from 152.1°. It accounts for **0.164 km³ (9.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 137 cm at the vent. The nearest accepted site is 4.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 1.619 | 100.0% | 0 | — | 0.898 |
| Quadrants | 1 | 1.781 | 100.0% | 0 | — | 1.093 |
| Outer distance band | 2 | 1.565 | 100.0% | 0 | — | 0.907 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.602 | 1.554 | 48.18 | 48.18 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.776 and 4.72 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
