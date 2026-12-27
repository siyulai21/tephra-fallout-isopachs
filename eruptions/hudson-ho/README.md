# Hudson Ho (Patagonia, Chile)

**Eruption age** 17.37 ± 0.07 cal ka BP · **Mapped fallout** Whole primary Ho fallout recorded in lake cores east and northeast of Hudson. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 9 observations · **15.9 km³ of bulk fallout** includes 14.16 km³ inside the 2.38 cm isopach and 1.732 km³ (10.9%) in the segmented exponential tail. The sparse-brackets screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 15.57 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 15.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-ho-reported.csv) · [Fitting CSV](../../data/inputs/hudson-ho-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-ho) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f25518e6666ac46193bf083eba3659ee8bae293/eruptions/hudson-ho/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/hudson-ho/unco-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-ho/UNCO.md)

[Phase observations](../../data/inputs/hudson-ho-phases.csv) · [9 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 1 partial

The concentric eastern arcs extend far onto the plains. Nine sites, concentrated along a short transect east of the vent, leave the distal closures poorly determined. **Sparse training data required radial predictions in 5 held-out folds. Limited contour support (sparse-brackets).**

![Hudson Ho (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 9 of 9 accepted records. The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **6.67 km³ (42.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 100 cm at the vent. The nearest accepted site is 85.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.321 | 100.0% | 0 | — | 0.458 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 3 | 1.579 | 100.0% | 0 | — | 0.905 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 17.1 | 15.62 | 23.68 | 15.23 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 7.89 and 46.7 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
