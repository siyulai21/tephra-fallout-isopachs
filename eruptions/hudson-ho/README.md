# Hudson Ho (Patagonia, Chile)

**Eruption age** 17.37 ± 0.07 cal ka BP · **Mapped fallout** Whole primary Ho fallout recorded in lake cores east and northeast of Hudson. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 9 observations · **19.93 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/hudson-ho-reported.csv) · [Fitting CSV](../../data/inputs/hudson-ho-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f25518e6666ac46193bf083eba3659ee8bae293/eruptions/hudson-ho/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/hudson-ho/unco-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-ho/UNCO.md)

[Phase observations](../../data/inputs/hudson-ho-phases.csv) · [9 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 1 partial

The 2 cm outer curve reaches 535 km from the vent. The model places 41.4% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 5 held-out folds.**

![Hudson Ho (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 9 of 9 accepted records. The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **8 km³ (40.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 91.9 cm at the vent. The nearest accepted site is 85.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 0 | — | — |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 0 | — | — | 0 | — | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 19.93 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 17.1 and 23.3 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
