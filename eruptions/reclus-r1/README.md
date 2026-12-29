# Reclús R1 (southern Patagonia, Chile and Argentina)

**Eruption age** ~14.9 cal ka BP · **Mapped fallout** Whole primary R1 fall, including three successive beds at Lago Dorotea. [Dating reference](https://doi.org/10.5027/andgeoV38n1-a06)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#reclus-r1/Single) · **17.41 km³** · 33 sections, including 30 complete logs and 3 lower bounds. The segmented exponential beyond 2 cm contributes 32.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 22 / 22 | 0.748 | 0.744 |
| Spatial blocks · minimum | 3 / 3 | 0.480 | 0.480 |
| Spatial blocks · range | 7 / 7 | 0.264 | 0.263 |
| Spatial blocks · upper | 1 / 1 | 0.864 | 0.864 |
| Outer quarter · measured | 6 / 6 | 0.448 | 0.427 |
| Outer quarter · range | 3 / 3 | 0.143 | 0.167 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Whole primary R1 fall, including three successive beds at Lago Dorotea

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 33 observations · **16.57 km³ of bulk fallout** includes 10.67 km³ inside the 2 cm isopach and 5.905 km³ (35.6%) in the segmented exponential tail. The extended-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 14.97 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 16.57 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/reclus-r1-hambre-reported.csv) · [Fitting CSV](../../data/inputs/reclus-r1-hambre-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#reclus-r1) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a1187a5dc632c401d663555e5641e27e019895be/eruptions/reclus-r1/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/reclus-r1/hambre-provenance.json) · [Field audit and sensitivity](../../data/audits/reclus-r1/README.md)

[Phase observations](../../data/inputs/reclus-r1-phases.csv) · [33 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 3 partial

The 1 cm survey outline encloses 33 of 33 sites. All lie in the southeast sector and the inner crest lacks proximal control. The lake and bog predictions near 16 cm exceed both the 4 cm lake ceiling and 7 cm net bog reading. The close pair cannot resolve the axis. The inferred outer field and tail depend on peat retention and the offshore gap. **Limited contour support (extended-perimeter).**

The 1 cm outer contour encloses 33 of 33 accepted records. The largest gap between station bearings spans 318.1° clockwise from 149.7°. It accounts for **6.59 km³ (39.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 36.5 cm at the vent. The nearest accepted site is 91.5 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 23 | 1.675 | 95.0% | 2 | 1.434 | 0.770 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 6 | 1.013 | 100.0% | 0 | — | 0.463 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 20.94 | 14.94 | 145 | 14.95 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 9.48 and 65.1 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
