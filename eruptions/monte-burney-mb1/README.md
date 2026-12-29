# Monte Burney MB1 (southern Patagonia, Chile)

**Eruption age** c. 9.05 cal ka BP · **Mapped fallout** Early Holocene MB1 fallout in southern Chile and Argentina, including Tierra del Fuego and the Skyring fjord system. [Dating reference](https://doi.org/10.4067/S0718-686X2013000200001)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb1/Single) · **8.053 km³** · 21 sections, including 20 complete logs and 1 lower bound. The segmented exponential beyond 2 cm contributes 71.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 15 / 15 | 1.549 | 1.750 |
| Spatial blocks · minimum | 1 / 1 | 1.122 | 1.122 |
| Spatial blocks · range | 5 / 5 | 1.171 | 1.171 |
| Outer quarter · measured | 5 / 5 | 1.238 | 1.772 |
| Outer quarter · range | 1 / 1 | 1.128 | 1.128 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Early Holocene MB1 fallout in southern Chile and Argentina, including Tierra del Fuego and the Skyring fjord system

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 21 observations · **8.011 km³ of bulk fallout** includes 2.015 km³ inside the 2 cm isopach and 5.996 km³ (74.9%) in the segmented exponential tail. The quarter-perimeter screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 5.974 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 8.011 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/monte-burney-mb1-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb1) · [Field provenance](../../data/audits/monte-burney-mb1/provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb1/README.md)

[Phase observations](../../data/inputs/monte-burney-mb1-phases.csv) · [21 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 20 complete, 1 partial

The 1 cm survey loop encloses 19 of 21 sections. The 4 cm loop extends east across Skyring but smooths the 26 cm Escarpada bed and misses the 5 cm minimum at Thomas Gould. No section lies within 48 km of the vent. The smooth 0.5 cm section contour reaches 904 km over the Atlantic, far beyond the last site at 344 km. Removing the six Tierra del Fuego sections halves the whole-section estimate. **Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation.**

The 1 cm outer contour encloses 19 of 21 accepted records. The largest gap between station bearings spans 267.1° clockwise from 165.1°. It accounts for **1.31 km³ (16.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 7.17 cm at the vent. The nearest accepted site is 48.1 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 2.175 | 81.2% | 1 | 1.716 | 1.504 |
| Quadrants | 15 | 1.860 | 92.3% | 1 | 1.533 | 1.101 |
| Outer distance band | 5 | 1.851 | 100.0% | 0 | — | 1.258 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 9.131 | 5.942 | 462.2 | 5.051 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3.54 and 44.6 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
