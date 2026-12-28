# Mentolat MEN1 (Patagonia, Chile)

**Eruption age** 7.69 cal ka BP · **Mapped fallout** Whole MEN1 primary fall, including the graded pumice and scoria where preserved. [Dating reference](https://doi.org/10.5027/andgeoV43n1-a01)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#mentolat-men1/Single) · **6.636 km³** · 17 sections, including 16 complete logs and 1 lower bound. The segmented exponential beyond 2 cm contributes 37.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 13 / 13 | 0.830 | 0.829 |
| Spatial blocks · minimum | 1 / 1 | 0.251 | 0.251 |
| Spatial blocks · range | 2 / 2 | 0.432 | 0.432 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 5 / 5 | 0.364 | 0.367 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#mentolat-men1/Survey) · Whole MEN1 primary fall, including the graded pumice and scoria where preserved

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **6.383 km³ of bulk fallout** includes 4.226 km³ inside the 1.68 cm isopach and 2.157 km³ (33.8%) in the segmented exponential tail. The extended-perimeter screen retains 9 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.705 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.383 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/mentolat-men1-edita-reported.csv) · [Fitting CSV](../../data/inputs/mentolat-men1-edita-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mentolat-men1) · [Field provenance](../../data/audits/mentolat-men1/edita-provenance.json) · [Field audit and sensitivity](../../data/audits/mentolat-men1/EDITA.md)

[Phase observations](../../data/inputs/mentolat-men1-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 1 partial

The 0.5 cm line encloses 16 of 17 sites. The lobe extends far southeast beyond the land records. At Laguna Edita the field gives 2.46 cm within the 2–3 cm contact range. The broad southern margin has little independent support. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter).**

![Mentolat MEN1 (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 16 of 17 accepted records. The largest gap between station bearings spans 267.0° clockwise from 172.8°. It accounts for **0.999 km³ (15.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 14.7 cm at the vent. The nearest accepted site is 54 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 14 | 1.131 | 100.0% | 0 | — | 0.806 |
| Quadrants | 14 | 2.588 | 90.9% | 0 | — | 2.391 |
| Outer distance band | 5 | 0.701 | 100.0% | 0 | — | 0.344 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 5.995 | 5.734 | 24.62 | 5.359 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3.32 and 14.8 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
