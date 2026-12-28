# Kīlauea (Hawaiʻi, USA)

**Eruption age** 11–27 May 1924 · **Mapped fallout** Ash and lapilli fall from the full Halemaʻumaʻu explosion sequence. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2026.108589)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#kilauea-1924/Single) · **0.002697 km³** · 195 sections, including 186 complete logs and 9 lower bounds. The segmented exponential beyond 1.41 cm contributes 29.5%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 8 / 8 | 0.708 | 0.708 |
| Spatial blocks · minimum | 9 / 9 | 1.782 | 2.223 |
| Spatial blocks · range | 157 / 157 | 0.212 | 0.245 |
| Spatial blocks · upper | 21 / 21 | 1.025 | 1.023 |
| Outer quarter · measured | 3 / 3 | 0.575 | 0.575 |
| Outer quarter · minimum | 3 / 3 | 3.176 | 4.620 |
| Outer quarter · range | 33 / 33 | 0.114 | 0.198 |
| Outer quarter · upper | 9 / 9 | 0.463 | 0.459 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#kilauea-1924/Survey) · Ash and lapilli fall from the full Halemaʻumaʻu explosion sequence

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 196 observations · **0.002727 km³ of bulk fallout** includes 0.001907 km³ inside the 1.19 cm isopach and 0.0008198 km³ (30.1%) in the segmented exponential tail. The quarter-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.00269 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.002727 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kilauea-1924-reported.csv) · [Fitting CSV](../../data/inputs/kilauea-1924-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kilauea-1924) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/79b1858d3c53ec4772d3954530c5d0012361845d/eruptions/kilauea-1924/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kilauea-1924/provenance.json) · [Field audit and sensitivity](../../data/audits/kilauea-1924/README.md)

[Phase observations](../../data/inputs/kilauea-1924-phases.csv) · [196 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 186 complete, 10 partial

The inner rings cross the dense arc around the crater. The wider northeast oval extends well outside that arc. Nearby measurements vary more than the smooth contours.

![Kīlauea (Hawaiʻi, USA) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 191 of 196 accepted records. The largest gap between station bearings spans 24.7° clockwise from 331.7°. It accounts for **0.00013 km³ (4.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 93 cm at the vent. The nearest accepted site is 0.489 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 2.233 | 87.5% | 7 | 2.684 | 1.367 |
| Quadrants | 10 | 1.822 | 87.5% | 7 | 2.457 | 1.576 |
| Outer distance band | 5 | 1.583 | 100.0% | 1 | 6.956 | 1.512 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.0109 | 0.002835 | 0.01141 | 0.01141 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.00458 and 0.0347 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
