# Oldoinyo Lengai (Tanzania)

**Eruption age** 2007–08 CE · **Mapped fallout** Cumulative ash and lapilli fall across all explosive phases. [Dating reference](https://doi.org/10.1186/s13617-015-0032-z)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 146 observations · **0.01312 km³ of bulk fallout** includes 0.006343 km³ inside the 2 cm isopach and 0.006781 km³ (51.7%) in the segmented exponential tail. The quarter-perimeter screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.01298 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.01312 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/oldoinyo-lengai-2007-sequence-reported.csv) · [Fitting CSV](../../data/inputs/oldoinyo-lengai-2007-sequence-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#oldoinyo-lengai-2007) · [Field provenance](../../data/audits/oldoinyo-lengai-2007/provenance.json) · [Field audit and sensitivity](../../data/audits/oldoinyo-lengai-2007/README.md)

[Phase observations](../../data/inputs/oldoinyo-lengai-2007-phases.csv) · [146 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 132 complete, 14 partial

The 2 cm contour contains 132 of 146 sites. The oval extends southwest beyond the western traverse. Most of the bulk estimate depends on extrapolation. Assigning the April 5 cap does not change the cumulative survey. **More than half of the estimate depends on extrapolation.**

![Oldoinyo Lengai (Tanzania) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 132 of 146 accepted records. The largest gap between station bearings spans 66.6° clockwise from 6.5°. It accounts for **0.000598 km³ (4.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 302 cm at the vent. The nearest accepted site is 0.653 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 1.139 | 100.0% | 14 | 1.380 | 1.245 |
| Quadrants | 104 | 1.595 | 100.0% | 14 | 1.109 | 1.059 |
| Outer distance band | 14 | 0.570 | 100.0% | 5 | 0.950 | 0.289 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3679 | 0.01446 | 2.975 | 2.975 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0816 and 2.06 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
