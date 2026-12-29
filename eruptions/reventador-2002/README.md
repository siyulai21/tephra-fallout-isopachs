# El Reventador (Ecuador)

**Eruption age** 3 November 2002 · **Mapped fallout** Ash fall observed 3–6 November, mixed compaction. [Dating reference](https://doi.org/10.1016/j.jsames.2026.105997)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002/Single) · **0.1139 km³** · 66 sections, including 22 complete logs and 44 lower bounds. The segmented exponential beyond 1.19 cm contributes 41.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

2 sections supply no usable sequence bound.

The outer contour encloses 59 of 66 sections.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 22 / 22 | 0.343 | 0.348 |
| Spatial blocks · minimum | 44 / 44 | 0.158 | 0.159 |
| Outer quarter · minimum | 15 / 15 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Ash fall observed 3–6 November, mixed compaction

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 68 observations · **0.08759 km³ of bulk fallout** includes 0.08337 km³ inside the 0.0526 cm isopach and 0.004215 km³ (4.8%) in the segmented exponential tail. The extended-perimeter screen retains 23 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.08715 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.08759 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/reventador-2002-survey-reported.csv) · [Fitting CSV](../../data/inputs/reventador-2002-survey-observations.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002) · [Field provenance](../../data/audits/reventador-2002/provenance.json)

[Phase observations](../../data/inputs/reventador-2002-phases.csv) · [68 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 22 complete, 46 partial

The 0.5 cm contour encloses 41 of 68 survey sites. The narrow east end closes beside the vent. The broad westward lobe crosses a large sampling gap, with just two proximal sites. The signed survey gives 0.85 cm against 1.46 cm at S31 and 2.20 against 2.25 cm at S50. Rain compaction and sampling times remain sources of scatter. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 41/68 records.**

The 0.5 cm outer contour encloses 41 of 68 accepted records. The largest gap between station bearings spans 209.5° clockwise from 284.1°. It accounts for **0.0102 km³ (11.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 6.36 cm at the vent. The nearest accepted site is 7.76 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 65 | 0.674 | 96.9% | 0 | — | 0.381 |
| Quadrants | 65 | 1.428 | 100.0% | 0 | — | 0.897 |
| Outer distance band | 14 | 1.626 | 85.7% | 0 | — | 0.839 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.09369 | 0.08783 | 0.0893 | 0.08695 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.049 and 0.235 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
