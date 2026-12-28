# Firiplaka tephra (Milos, Greece)

**Eruption age** c. 37 ka · **Mapped fallout** Undivided primary fallout of the CA7 eruption in the Aegean Sea. [Dating reference](https://doi.org/10.1029/2021GC010011)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka/Single) · **1.934 km³** · 15 sections, including 13 complete logs and 2 lower bounds. The segmented exponential beyond 1 cm contributes 18.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 13 / 13 | 0.942 | 0.953 |
| Spatial blocks · minimum | 2 / 2 | 0.660 | 0.660 |
| Outer quarter · measured | 4 / 4 | 0.822 | 0.814 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka/Survey) · Undivided primary fallout of the CA7 eruption in the Aegean Sea

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 15 observations · **1.81 km³ of bulk fallout** includes 1.381 km³ inside the 1 cm isopach and 0.4294 km³ (23.7%) in the segmented exponential tail. The limited-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.691 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.81 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/milos-firiplaka-iodp398-reported.csv) · [Fitting CSV](../../data/inputs/milos-firiplaka-iodp398-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#milos-firiplaka) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e8bd4feb415784e8ed9f9198f9ba09b2e11af1f5/eruptions/milos-firiplaka/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/milos-firiplaka/iodp398-provenance.json) · [Field audit and sensitivity](../../data/audits/milos-firiplaka/README.md)

[Phase observations](../../data/inputs/milos-firiplaka-phases.csv) · [15 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 13 complete, 2 partial

The 0.5 cm outline encloses all 15 sites. Much of the eastern lobe lies between isolated cores. The 9 cm bed at U1599A has an inferred CA7 correlation. Omitting it raises the survey estimate by about 7%. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter).**

![Firiplaka tephra (Milos, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 15 of 15 accepted records. The largest gap between station bearings spans 214.2° clockwise from 224.3°. It accounts for **0.46 km³ (25.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 26.8 cm at the vent. The nearest accepted site is 11.5 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 14 | 1.659 | 87.5% | 1 | 0.450 | 0.876 |
| Quadrants | 14 | 1.779 | 100.0% | 1 | 0.644 | 1.521 |
| Outer distance band | 4 | 1.606 | 75.0% | 0 | — | 0.928 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.816 | 1.691 | 9.699 | 1.627 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.09 and 3.86 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
