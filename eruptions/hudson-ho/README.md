# Hudson Ho (Patagonia, Chile)

**Eruption age** 18.46 ± 0.50 cal ka BP · **Mapped fallout** Hudson Ho fallout in ten lake cores and a fen core east and northeast of the volcano. [Dating reference](https://doi.org/10.1017/qua.2018.81)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-ho/Single) · **15.41 km³** · 11 sections, including 10 complete logs and 1 lower bound. The segmented exponential beyond 2.38 cm contributes 11.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 7 / 9 | 0.369 | 0.369 |
| Spatial blocks · minimum | 1 / 1 | 0.466 | 0.466 |
| Spatial blocks · range | 0 / 1 | — | — |
| Outer quarter · measured | 0 / 2 | — | — |
| Outer quarter · range | 0 / 1 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-ho/Survey) · Hudson Ho fallout in ten lake cores and a fen core east and northeast of the volcano

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 11 observations · **15.09 km³ of bulk fallout** includes 13.27 km³ inside the 2.38 cm isopach and 1.815 km³ (12.0%) in the segmented exponential tail. The sparse-brackets screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 14.74 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 15.09 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-ho-pollux-reported.csv) · [Fitting CSV](../../data/inputs/hudson-ho-pollux-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-ho) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f25518e6666ac46193bf083eba3659ee8bae293/eruptions/hudson-ho/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/hudson-ho/pollux-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-ho/POLLUX.md)

[Phase observations](../../data/inputs/hudson-ho-phases.csv) · [11 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 10 complete, 1 partial

The 32 cm line encloses ten of eleven sites. Data cluster east of the vent. The map gives 54.5 cm against 42 cm at Mallín Pollux and 32.3 cm against 19–23 cm at La Trapananda. Without Lago Shaman the diagnostic fit loses its terminal anchor. **Sparse training data required radial predictions in 2 held-out folds. Limited contour support (sparse-brackets).**

![Hudson Ho (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 32 cm outer contour encloses 10 of 11 accepted records. The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **6.44 km³ (42.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 95.3 cm at the vent. The nearest accepted site is 85.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 1/1 | 1 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 1.299 | 100.0% | 0 | — | 0.660 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 2 | 1.601 | 100.0% | 0 | — | 1.238 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 16.21 | 14.86 | 26.04 | 14.37 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 7.56 and 44.5 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
