# Oldoinyo Lengai (Tanzania)

**Eruption age** 2007–08 CE · **Mapped fallout** Cumulative ash and lapilli fall across all explosive phases. [Dating reference](https://doi.org/10.1186/s13617-015-0032-z)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#oldoinyo-lengai-2007/Single) · **0.02338 km³** · 172 sections, including 158 complete logs and 14 lower bounds. The segmented exponential beyond 2 cm contributes 58.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 104 / 104 | 0.451 | 0.525 |
| Spatial blocks · minimum | 14 / 14 | 0.468 | 0.812 |
| Spatial blocks · range | 52 / 52 | 0.498 | 0.546 |
| Spatial blocks · upper | 2 / 2 | 0.697 | 0.697 |
| Outer quarter · measured | 15 / 15 | 0.297 | 0.305 |
| Outer quarter · minimum | 7 / 7 | 0.299 | 0.927 |
| Outer quarter · range | 21 / 21 | 0.389 | 0.456 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Cumulative ash and lapilli fall across all explosive phases

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 172 observations · **0.02087 km³ of bulk fallout** includes 0.009076 km³ inside the 2 cm isopach and 0.01179 km³ (56.5%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.02087 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.02087 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/oldoinyo-lengai-2007-naiyobi-reported.csv) · [Fitting CSV](../../data/inputs/oldoinyo-lengai-2007-naiyobi-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#oldoinyo-lengai-2007) · [Field provenance](../../data/audits/oldoinyo-lengai-2007/naiyobi-provenance.json) · [Field audit and sensitivity](../../data/audits/oldoinyo-lengai-2007/README.md)

[Phase observations](../../data/inputs/oldoinyo-lengai-2007-phases.csv) · [172 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 158 complete, 14 partial

The 2 cm loop encloses 158 of 172 sites. All five levels close, but the west and southwest flanks remain sparse. W1 maps at 6.6 cm against 11.7–34 cm. Naiyobi maps at 3.4 cm against 5–6 cm. The far western reach depends on extrapolation and some southeastern sites lie outside the outer line. **More than half of the estimate depends on extrapolation.**

The 2 cm outer contour encloses 158 of 172 accepted records. The largest gap between station bearings spans 66.6° clockwise from 6.5°. It accounts for **0.00047 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 351 cm at the vent. The nearest accepted site is 0.653 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 0.908 | 98.8% | 14 | 0.884 | 0.493 |
| Quadrants | 104 | 1.609 | 94.7% | 14 | 0.938 | 1.030 |
| Outer distance band | 15 | 0.571 | 100.0% | 7 | 0.843 | 0.285 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.4368 | 0.02377 | 5.547 | 5.547 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0984 and 2.44 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
