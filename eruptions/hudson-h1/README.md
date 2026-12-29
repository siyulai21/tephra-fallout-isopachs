# Hudson, H1 eruption (Chile)

**Eruption age** ~8,440 cal yr BP (lake chronology) · **Mapped fallout** All primary H1 fallout across Patagonia and Tierra del Fuego, including undivided distal beds. [Dating reference](https://doi.org/10.5027/andgeoV43n1-a01)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h1/Single) · **61.93 km³** · 43 sections, including 41 complete logs and 2 lower bounds. The segmented exponential beyond 2.38 cm contributes 35.5%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 38 / 38 | 0.773 | 0.770 |
| Spatial blocks · minimum | 2 / 2 | 0.000 | 0.000 |
| Spatial blocks · range | 3 / 3 | 1.315 | 1.315 |
| Outer quarter · measured | 11 / 11 | 0.717 | 0.715 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

All primary H1 fallout across Patagonia and Tierra del Fuego, including undivided distal beds

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 43 observations · **64.1 km³ of bulk fallout** includes 39.69 km³ inside the 2.38 cm isopach and 24.41 km³ (38.1%) in the segmented exponential tail. The extended-perimeter screen retains 9 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 54.11 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 64.1 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-h1-reported.csv) · [Fitting CSV](../../data/inputs/hudson-h1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h1) · [Field provenance](../../data/audits/hudson-h1/provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-h1/README.md)

[Phase observations](../../data/inputs/hudson-h1-phases.csv) · [43 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 41 complete, 2 partial

Single closes 2, 4 and 8 cm at 1,746, 1,375 and 940 km SSE (154.5°). The survey extends 0.5 cm far into the Southern Ocean. Near the vent and across the western and eastern flanks there is little direct control. The 8 cm line misses eight measurements, including 20 cm at 93-21G (fit 6.5 cm). No 16 cm loop resolves. Cardiel and Túnel fit too thick. The tail beyond 2.38 cm supplies 35.5% of 61.93 km³. Removing the thin GC2 peat record raises Single to 122.53 km³. Treat the distal extent and volume as highly uncertain. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter).**

The 2 cm outer contour encloses 39 of 43 accepted records. The largest gap between station bearings spans 182.5° clockwise from 179.8°. It accounts for **2.45 km³ (3.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 12.7 cm at the vent. The nearest accepted site is 51.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 38 | 1.465 | 88.5% | 2 | 0.339 | 0.772 |
| Quadrants | 38 | 2.283 | 100.0% | 2 | 1.771 | 2.006 |
| Outer distance band | 11 | 1.219 | 100.0% | 0 | — | 0.711 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 63.06 | 55 | 334.9 | 48.98 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 33.9 and 150 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
