# Cerro Negro (Nicaragua)

**Eruption age** 29 May–6 December 1995 · **Mapped fallout** Primary ash and scoria fall across the full 1995 sequence. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=344070&vtab=Eruptions)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-negro-1995/Single) · **0.005874 km³** · 83 sections, including 0 complete logs and 83 lower bounds. The segmented exponential beyond 0.354 cm contributes 25.4%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

**Only minima are available.** The data cannot identify a unique deposit volume.

**No resolved thin-side band.** Volume depends on the assumed missing fraction and model slope.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · minimum | 83 / 83 | 0.101 | 0.155 |
| Outer quarter · minimum | 21 / 21 | 0.057 | 0.559 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-negro-1995/Survey) · Primary ash and scoria fall across the full 1995 sequence

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 83 observations · **0.003508 km³ of bulk fallout** includes 0.002615 km³ inside the 0.21 cm isopach and 0.0008932 km³ (25.5%) in the segmented exponential tail. The quarter-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.0034 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.003508 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cerro-negro-1995-reported.csv) · [Fitting CSV](../../data/inputs/cerro-negro-1995-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-negro-1995) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/cc88d77707dea45c151218f0f8aaba049f6127f5/eruptions/cerro-negro-1995/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/cerro-negro-1995/provenance.json) · [Field audit and sensitivity](../../data/audits/cerro-negro-1995/README.md)

[Phase observations](../../data/inputs/cerro-negro-1995-phases.csv) · [83 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 83 partial

The nested ovals extend west-southwest with little spill east of the vent. The thin end runs beyond the western transects. Several flank sites fall outside the displayed footprint. **Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. The 0.5 cm line encloses only 71/83 records.**

![Cerro Negro (Nicaragua) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 71 of 83 accepted records. The largest gap between station bearings spans 151.7° clockwise from 14.1°. It accounts for **6.34e-05 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 46.4 cm at the vent. The nearest accepted site is 0.523 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 83 | 0.893 | — |
| Quadrants | 0 | — | — | 83 | 0.781 | — |
| Outer distance band | 0 | — | — | 21 | 0.580 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.006609 | 0.00347 | 0.01397 | 0.003673 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.00328 and 0.0222 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
