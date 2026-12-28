# Kolumbo (Aegean Sea, Greece)

**Eruption age** 1650 CE · **Mapped fallout** Primary fallout from all September–December explosions in undivided marine ash beds. [Dating reference](https://doi.org/10.1007/s00445-025-01824-1)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650/Single) · **3.392 km³** · 13 sections, including 11 complete logs and 2 lower bounds. The segmented exponential beyond 2.38 cm contributes 78.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 11 / 11 | 1.403 | 1.231 |
| Spatial blocks · minimum | 2 / 2 | 6.296 | 5.539 |
| Outer quarter · measured | 3 / 3 | 0.872 | 0.872 |
| Outer quarter · minimum | 1 / 1 | 2.714 | 3.908 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650/Survey) · Primary fallout from all September–December explosions in undivided marine ash beds

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 13 observations · **3.758 km³ of bulk fallout** includes 0.6151 km³ inside the 2.38 cm isopach and 3.143 km³ (83.6%) in the segmented exponential tail. The limited-perimeter screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 2.619 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.758 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kolumbo-1650-iodp398-reported.csv) · [Fitting CSV](../../data/inputs/kolumbo-1650-iodp398-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650) · [Field provenance](../../data/audits/kolumbo-1650/iodp398-provenance.json) · [Field audit and sensitivity](../../data/audits/kolumbo-1650/README.md)

[Phase observations](../../data/inputs/kolumbo-1650-phases.csv) · [13 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 2 partial

The 1 cm outline encloses 12 of 13 sites. Only one site constrains much of the northern extension. U1592A adds a 6 cm bed east of the vent. The inferred airfall share and long outer tail remain uncertain. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

![Kolumbo (Aegean Sea, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 12 of 13 accepted records. The largest gap between station bearings spans 122.4° clockwise from 108.7°. It accounts for **0.331 km³ (8.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 9.19 cm at the vent. The nearest accepted site is 10.9 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 12 | 1.758 | 91.7% | 1 | 3.274 | 2.165 |
| Quadrants | 12 | 1.619 | 100.0% | 1 | 2.016 | 0.978 |
| Outer distance band | 4 | 1.788 | 100.0% | 0 | — | 1.325 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 4.935 | 2.484 | 984.7 | 3.205 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.28 and 51.1 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
