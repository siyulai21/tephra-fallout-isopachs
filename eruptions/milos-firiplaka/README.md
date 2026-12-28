# Firiplaka tephra (Milos, Greece)

**Eruption age** c. 37 ka · **Mapped fallout** Undivided primary fallout of the CA7 eruption in the Aegean Sea. [Dating reference](https://doi.org/10.1029/2021GC010011)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka/Single) · **1.949 km³** · 14 sections, including 12 complete logs and 2 lower bounds. The segmented exponential beyond 1.19 cm contributes 34.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 12 / 12 | 0.700 | 0.702 |
| Spatial blocks · minimum | 2 / 2 | 0.875 | 0.883 |
| Outer quarter · measured | 4 / 4 | 0.857 | 0.866 |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka/Survey) · Undivided primary fallout of the CA7 eruption in the Aegean Sea

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 14 observations · **1.945 km³ of bulk fallout** includes 1.268 km³ inside the 1.19 cm isopach and 0.6767 km³ (34.8%) in the segmented exponential tail. The limited-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.753 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.945 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/milos-firiplaka-reported.csv) · [Fitting CSV](../../data/inputs/milos-firiplaka-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e8bd4feb415784e8ed9f9198f9ba09b2e11af1f5/eruptions/milos-firiplaka/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/milos-firiplaka/provenance.json) · [Field audit and sensitivity](../../data/audits/milos-firiplaka/README.md)

[Phase observations](../../data/inputs/milos-firiplaka-phases.csv) · [14 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 12 complete, 2 partial

The small western end opens east across the sea. A few cores near the southern and eastern edges have high leverage on the outermost oval. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter).**

![Firiplaka tephra (Milos, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 13 of 14 accepted records. The largest gap between station bearings spans 214.2° clockwise from 224.3°. It accounts for **0.532 km³ (27.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 28.8 cm at the vent. The nearest accepted site is 11.5 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 13 | 1.506 | 85.4% | 1 | 0.489 | 0.779 |
| Quadrants | 13 | 1.754 | 100.0% | 1 | 0.644 | 1.377 |
| Outer distance band | 4 | 1.582 | 75.0% | 0 | — | 0.878 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.875 | 1.752 | 19.42 | 1.699 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.1 and 4.06 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
