# Sii Aks (Tseax, Canada)

**Eruption age** c. 1700 CE · **Mapped fallout** Satellite and main-cone primary tephra fall. [Dating reference](https://doi.org/10.1007/s00445-026-01941-5)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sii-aks-1700/Single) · **0.00459 km³** · 118 sections, including 93 complete logs and 25 lower bounds. The segmented exponential beyond 1.41 cm contributes 2.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 89 / 89 | 0.841 | 0.830 |
| Spatial blocks · minimum | 25 / 25 | 0.197 | 0.197 |
| Spatial blocks · range | 4 / 4 | 0.419 | 0.419 |
| Outer quarter · measured | 27 / 27 | 1.535 | 1.539 |
| Outer quarter · minimum | 1 / 1 | 0.024 | 0.024 |
| Outer quarter · range | 2 / 2 | 1.259 | 1.259 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#sii-aks-1700/Survey) · Satellite and main-cone primary tephra fall

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 118 observations · **0.001802 km³ of bulk fallout** includes 0.001727 km³ inside the 1.19 cm isopach and 7.54e-05 km³ (4.2%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.001793 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.001802 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sii-aks-1700-reported.csv) · [Fitting CSV](../../data/inputs/sii-aks-1700-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sii-aks-1700) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/bf17a2612fb86ca97bd216467b97aa5837ef44ea/eruptions/sii-aks-1700/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/sii-aks-1700/provenance.json) · [Field audit and sensitivity](../../data/audits/sii-aks-1700/README.md)

[Phase observations](../../data/inputs/sii-aks-1700-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 93 complete, 25 partial

The compact vent loops open north-northeast. The gradient on the western traverse is well sampled. Few observations approach the northern tip of the 1 cm outline. **Limited contour support (extended-perimeter).**

![Sii Aks (Tseax, Canada) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 115 of 118 accepted records. The largest gap between station bearings spans 26.7° clockwise from 206.8°. It accounts for **3.04e-05 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 119 cm at the vent. The nearest accepted site is 0.215 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.490 | 100.0% | 25 | 0.988 | 0.882 |
| Quadrants | 89 | 1.691 | 98.6% | 25 | 1.113 | 1.054 |
| Outer distance band | 27 | 1.919 | 96.3% | 1 | 1.012 | 1.466 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.00221 | 0.001797 | 0.001924 | 0.001767 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.00132 and 0.00466 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
