# Sakurajima, Takatoge 4 (P15), southern Kyushu

**Eruption age** c. 24,000 cal yr BP · **Mapped fallout** P15 (Sz-Tk4) pumice fall with associated ash and lithics, whole local deposit. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p15/Single) · **0.2869 km³** · 13 sections, including 13 complete logs and 0 lower bounds. The segmented exponential beyond 11.3 cm contributes 61.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 11 / 11 | 0.609 | 0.620 |
| Spatial blocks · upper | 2 / 2 | 0.000 | 0.000 |
| Outer quarter · measured | 0 / 2 | — | — |
| Outer quarter · upper | 0 / 2 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P15 (Sz-Tk4) pumice fall with associated ash and lithics, whole local deposit

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 13 observations · **0.2868 km³ of bulk fallout** includes 0.1109 km³ inside the 11.3 cm isopach and 0.1759 km³ (61.3%) in the segmented exponential tail. The sparse-brackets screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 0.2338 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2868 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p15-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p15-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p15) · [Field provenance](../../data/audits/sakurajima-p15/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p15/README.md)

[Phase observations](../../data/inputs/sakurajima-p15-phases.csv) · [13 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 13 complete, 0 partial

Three nested loops extend east-southeast. The 4 cm contour encloses all 13 sites. The 16 cm contour includes the 11–12 cm beds at marks 27, 29 and 31 but the field predicts only 30 cm at the 98 cm Takatoge core. The western closure lacks observations. Extrapolation supplies 61% of volume. **Sparse training data required radial predictions in 4 held-out folds. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

The 4 cm outer contour encloses 13 of 13 accepted records. The largest gap between station bearings spans 292.7° clockwise from 136.8°. It accounts for **0.0894 km³ (31.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 53.6 cm at the vent. The nearest accepted site is 8.58 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.338 | 100.0% | 0 | — | 0.544 |
| Quadrants | 3 | 1.527 | 100.0% | 0 | — | 0.825 |
| Outer distance band | 2 | 0.991 | 100.0% | 0 | — | 0.284 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.1949 | 0.2385 | 48.5 | 0.2352 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.108 and 0.431 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
