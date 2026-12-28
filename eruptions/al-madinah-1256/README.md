# Al Madinah (Saudi Arabia)

**Eruption age** 1256 CE · **Mapped fallout** Composite scoria lapilli and ash fall from the Harrat Rahat fissure. [Dating reference](https://doi.org/10.1007/s00445-014-0890-y)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#al-madinah-1256/Single) · **0.01186 km³** · 124 sections, including 111 complete logs and 13 lower bounds. The segmented exponential beyond 4 cm contributes 38.5%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 110 / 110 | 0.619 | 0.721 |
| Spatial blocks · minimum | 13 / 13 | 0.000 | 0.000 |
| Spatial blocks · upper | 1 / 1 | 1.530 | 1.530 |
| Outer quarter · measured | 24 / 24 | 0.435 | 0.493 |
| Outer quarter · minimum | 7 / 7 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#al-madinah-1256/Survey) · Composite scoria lapilli and ash fall from the Harrat Rahat fissure

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 124 observations · **0.0075 km³ of bulk fallout** includes 0.005464 km³ inside the 3.36 cm isopach and 0.002035 km³ (27.1%) in the segmented exponential tail. The quarter-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.007255 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.0075 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/al-madinah-1256-reported.csv) · [Fitting CSV](../../data/inputs/al-madinah-1256-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#al-madinah-1256) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/24f7d19c09258a77cb5ee225395da5cc4bc0d52f/eruptions/al-madinah-1256/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/al-madinah-1256/provenance.json) · [Field audit and sensitivity](../../data/audits/al-madinah-1256/README.md)

[Phase observations](../../data/inputs/al-madinah-1256-phases.csv) · [124 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 111 complete, 13 partial

The compact vent rings broaden to the southwest. Stations concentrate around the inner loops, leaving the outer western and eastern ends poorly constrained.

![Al Madinah (Saudi Arabia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 121 of 124 accepted records. The largest gap between station bearings spans 32.3° clockwise from 326.1°. It accounts for **0.000261 km³ (3.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 276 cm at the vent. The nearest accepted site is 0.306 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 110 | 1.239 | 100.0% | 13 | 0.353 | 0.726 |
| Quadrants | 110 | 1.413 | 100.0% | 13 | 0.202 | 0.833 |
| Outer distance band | 24 | 1.025 | 100.0% | 7 | 0.141 | 0.529 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.02312 | 0.007472 | 0.2205 | 0.006991 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0106 and 0.0637 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
