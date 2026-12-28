# Sakurajima, Takatoge 6 (P17), southern Kyushu

**Eruption age** c. 26,000 cal yr BP · **Mapped fallout** P17 (Sz-Tk6) scoria, pumice, lithic-rich fall and associated ash, measured together. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p17/Single) · **0.3419 km³** · 33 sections, including 33 complete logs and 0 lower bounds. The segmented exponential beyond 11.3 cm contributes 41.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 29 / 29 | 0.474 | 0.463 |
| Spatial blocks · upper | 4 / 4 | 0.000 | 0.000 |
| Outer quarter · measured | 6 / 6 | 0.623 | 0.623 |
| Outer quarter · upper | 3 / 3 | 0.001 | 0.001 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p17/Survey) · P17 (Sz-Tk6) scoria, pumice, lithic-rich fall and associated ash, measured together

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 33 observations · **0.3419 km³ of bulk fallout** includes 0.2007 km³ inside the 11.3 cm isopach and 0.1413 km³ (41.3%) in the segmented exponential tail. The quarter-perimeter screen retains 8 ranks. The outermost 8 set the initial slope. A single exponential fitted over one doubling gives 0.2957 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3419 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p17-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p17-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p17) · [Field provenance](../../data/audits/sakurajima-p17/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p17/README.md)

[Phase observations](../../data/inputs/sakurajima-p17-phases.csv) · [33 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 33 complete, 0 partial

The 4–32 cm loops extend east across the Ōsumi Peninsula. The median smooths the 73 and 60 cm drill columns to about 43 and 42 cm. The 8 cm outline misses marks 58 and 78. The 32 cm line misses six thick sections, including the eastern 40 cm at 72. The western margin and southern tail are sparsely constrained. Two excavation ceilings overlap visually at regional scale. All three views use modern relief.

![Sakurajima, Takatoge 6 (P17), southern Kyushu at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 31 of 33 accepted records. The largest gap between station bearings spans 151.6° clockwise from 156.8°. It accounts for **0.0143 km³ (4.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 76.9 cm at the vent. The nearest accepted site is 8.58 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 29 | 0.930 | 96.9% | 0 | — | 0.466 |
| Quadrants | 29 | 1.175 | 100.0% | 0 | — | 0.588 |
| Outer distance band | 6 | 1.029 | 100.0% | 0 | — | 0.620 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2814 | 0.2967 | 6.348 | 0.2703 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.181 and 0.586 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
