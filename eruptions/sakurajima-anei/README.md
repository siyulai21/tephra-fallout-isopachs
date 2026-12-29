# Sakurajima An-ei eruption

**Eruption age** 1779–1782 CE · **Mapped fallout** P2 fallout including Kurokami Seto as a conditional ceiling · 102 sites. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei/Single) · **1.953 km³** · 101 sections, including 92 complete logs and 9 lower bounds. The segmented exponential beyond 2.38 cm contributes 73.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 84 / 84 | 1.064 | 1.246 |
| Spatial blocks · minimum | 9 / 9 | 0.443 | 1.231 |
| Spatial blocks · range | 7 / 7 | 1.632 | 2.576 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 18 / 18 | 1.610 | 2.461 |
| Outer quarter · minimum | 4 / 4 | 0.985 | 2.758 |
| Outer quarter · range | 4 / 4 | 2.056 | 3.707 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P2 fallout including Kurokami Seto as a conditional ceiling · 102 sites

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 102 observations · **0.3102 km³ of bulk fallout** includes 0.2171 km³ inside the 2.38 cm isopach and 0.09306 km³ (30.0%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3042 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3102 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-anei-seto-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-anei-seto-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei) · [Field provenance](../../data/audits/Sakurajima-historical/anei/seto-provenance.json) · [Field audit and sensitivity](../../data/audits/Sakurajima-historical/anei/seto.md)

[Phase observations](../../data/inputs/sakurajima-anei-phases.csv) · [102 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 92 complete, 10 partial

The 2 cm outline encloses 97 of 102 sites. The eastern lobe extends beyond the dense proximal readings. Kurokami Seto provides only a conditional ceiling. Sparse outer measurements show large withheld errors. **Limited contour support (extended-perimeter).**

The 2 cm outer contour encloses 97 of 102 accepted records. The largest gap between station bearings spans 104.2° clockwise from 205.5°. It accounts for **0.0167 km³ (5.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 930 cm at the vent. The nearest accepted site is 2.23 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 87 | 1.668 | 92.6% | 5 | 0.579 | 1.128 |
| Quadrants | 87 | 1.721 | 98.5% | 5 | 0.355 | 1.310 |
| Outer distance band | 18 | 2.111 | 83.3% | 3 | 0.441 | 1.730 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 14.73 | 0.3187 | 1.07 | 1.07 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 5.78 and 43.9 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
