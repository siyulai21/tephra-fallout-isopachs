# Belbaşhanı (Hasandağ, Türkiye)

**Eruption age** ca. 400 ka · **Mapped fallout** Plinian pumice, terminal ash and intercalated pumice falls. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2025.108345)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#belbashani/Single) · **2.913 km³** · 17 sections, including 11 complete logs and 6 lower bounds. The segmented exponential beyond 152 cm contributes 66.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 9 / 9 | 1.294 | 1.489 |
| Spatial blocks · minimum | 6 / 6 | 0.517 | 0.602 |
| Spatial blocks · range | 2 / 2 | 0.675 | 0.675 |
| Outer quarter · measured | 4 / 4 | 0.154 | 0.612 |
| Outer quarter · minimum | 1 / 1 | 0.431 | 0.741 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#belbashani/Survey) · Plinian pumice, terminal ash and intercalated pumice falls

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **1.969 km³ of bulk fallout** includes 0.5768 km³ inside the 152 cm isopach and 1.392 km³ (70.7%) in the segmented exponential tail. The limited-perimeter screen retains 7 ranks. The outermost 7 set the initial slope. A single exponential fitted over one doubling gives 1.715 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.969 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/belbashani-reported.csv) · [Fitting CSV](../../data/inputs/belbashani-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#belbashani) · [Field provenance](../../data/audits/belbashani/provenance.json) · [Field audit and sensitivity](../../data/audits/belbashani/README.md)

[Phase observations](../../data/inputs/belbashani-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 6 partial

The tightly nested core broadens eastward. A few northern points constrain the axis, but the 64 cm eastern closure and the southern flank are poorly observed. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

![Belbaşhanı (Hasandağ, Türkiye) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 64 cm outer contour encloses 16 of 17 accepted records. The largest gap between station bearings spans 174.9° clockwise from 197.6°. It accounts for **0.25 km³ (12.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.24e+03 cm at the vent. The nearest accepted site is 1.72 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.425 | 100.0% | 6 | 0.819 | 1.051 |
| Quadrants | 9 | 1.698 | 100.0% | 6 | 0.832 | 1.101 |
| Outer distance band | 4 | 1.233 | 100.0% | 1 | 1.750 | 0.614 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 6.946 | 1.778 | 2429 | 2429 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 2.25 and 42.2 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
