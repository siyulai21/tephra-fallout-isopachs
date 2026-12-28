# Reclús R1 (southern Patagonia, Chile and Argentina)

**Eruption age** ~14.9 cal ka BP · **Mapped fallout** Whole primary R1 fall, including three successive beds at Lago Dorotea. [Dating reference](https://doi.org/10.5027/andgeoV38n1-a06)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#reclus-r1/Single) · **16.72 km³** · 32 sections, including 30 complete logs and 2 lower bounds. The segmented exponential beyond 2 cm contributes 26.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 24 / 24 | 0.749 | 0.756 |
| Spatial blocks · minimum | 2 / 2 | 0.716 | 0.716 |
| Spatial blocks · range | 6 / 6 | 0.254 | 0.254 |
| Outer quarter · measured | 6 / 6 | 0.396 | 0.377 |
| Outer quarter · range | 2 / 2 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#reclus-r1/Survey) · Whole primary R1 fall, including three successive beds at Lago Dorotea

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 32 observations · **14.67 km³ of bulk fallout** includes 10.67 km³ inside the 2 cm isopach and 3.993 km³ (27.2%) in the segmented exponential tail. The extended-perimeter screen retains 15 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 13.72 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 14.67 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/reclus-r1-hambre-reported.csv) · [Fitting CSV](../../data/inputs/reclus-r1-hambre-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#reclus-r1) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a1187a5dc632c401d663555e5641e27e019895be/eruptions/reclus-r1/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/reclus-r1/hambre-provenance.json) · [Field audit and sensitivity](../../data/audits/reclus-r1/README.md)

[Phase observations](../../data/inputs/reclus-r1-phases.csv) · [32 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 2 partial

The 1 cm outline contains all 32 sites and projects well offshore to the southeast. The field gives 10.8 cm within the conditional 10–14 cm range at Beef-Penguin. The corrected Puerto del Hambre location falls near the southern flank at 1.78 cm against 3 cm. **Limited contour support (extended-perimeter).**

![Reclús R1 (southern Patagonia, Chile and Argentina) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 32 of 32 accepted records. The largest gap between station bearings spans 318.1° clockwise from 149.7°. It accounts for **5.97 km³ (40.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 65 cm at the vent. The nearest accepted site is 91.5 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 25 | 1.695 | 95.0% | 1 | 2.275 | 0.805 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 6 | 0.895 | 100.0% | 0 | — | 0.398 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 26.66 | 13.74 | 61.41 | 14.27 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 11.5 and 83 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
