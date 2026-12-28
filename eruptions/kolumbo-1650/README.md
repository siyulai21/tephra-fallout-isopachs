# Kolumbo (Aegean Sea, Greece)

**Eruption age** 1650 CE · **Mapped fallout** Primary fallout from all September–December explosions in undivided marine ash beds. [Dating reference](https://doi.org/10.1007/s00445-025-01824-1)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650/Single) · **4.412 km³** · 12 sections, including 10 complete logs and 2 lower bounds. The segmented exponential beyond 1.47 cm contributes 68.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 10 / 10 | 1.167 | 1.200 |
| Spatial blocks · minimum | 2 / 2 | 5.513 | 5.476 |
| Outer quarter · measured | 2 / 2 | 1.434 | 1.349 |
| Outer quarter · minimum | 1 / 1 | 4.763 | 4.678 |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650/Survey) · Primary fallout from all September–December explosions in undivided marine ash beds

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 12 observations · **4.23 km³ of bulk fallout** includes 1.344 km³ inside the 1.41 cm isopach and 2.886 km³ (68.2%) in the segmented exponential tail. The sparse-brackets screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.588 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 4.23 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kolumbo-1650-reported.csv) · [Fitting CSV](../../data/inputs/kolumbo-1650-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kolumbo-1650) · [Field provenance](../../data/audits/kolumbo-1650/provenance.json) · [Field audit and sensitivity](../../data/audits/kolumbo-1650/README.md)

[Phase observations](../../data/inputs/kolumbo-1650-phases.csv) · [12 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 10 complete, 2 partial

The round inner contour broadens northeast over the Aegean. Most sites lie near the centre or the eastern islands. The northern side of the 1 cm line is weakly constrained. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Kolumbo (Aegean Sea, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 11 of 12 accepted records. The largest gap between station bearings spans 122.4° clockwise from 108.7°. It accounts for **0.327 km³ (7.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 8.99 cm at the vent. The nearest accepted site is 10.9 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.776 | 91.7% | 1 | 3.323 | 2.195 |
| Quadrants | 11 | 1.649 | 100.0% | 1 | 2.016 | 1.018 |
| Outer distance band | 3 | 2.107 | 100.0% | 0 | — | 1.842 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 3.997 | 3.513 | 701.1 | 3.26 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.23 and 34.1 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
