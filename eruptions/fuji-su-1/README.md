# Fuji, Subashiriguchi-Umagaeshi 1 eruption (Japan)

**Eruption age** c. 170 cal CE · **Mapped fallout** Whole SU-1 scoria fall from the southeast fissure, excluding cone deposits. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-su-1/Single) · **0.07268 km³** · 17 sections, including 17 complete logs and 0 lower bounds. The segmented exponential beyond 4.76 cm contributes 61.5%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 12 / 17 | 0.633 | 0.633 |
| Outer quarter · measured | 0 / 5 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-su-1/Survey) · Whole SU-1 scoria fall from the southeast fissure, excluding cone deposits

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **0.07269 km³ of bulk fallout** includes 0.02799 km³ inside the 4.76 cm isopach and 0.04471 km³ (61.5%) in the segmented exponential tail. The sparse-brackets screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 0.05842 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.07269 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-su-1-reported.csv) · [Fitting CSV](../../data/inputs/fuji-su-1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-su-1) · [Field provenance](../../data/audits/fuji-su-1/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-su-1/README.md)

[Phase observations](../../data/inputs/fuji-su-1-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 17 complete, 0 partial

The 4 and 8 cm loops close around the fissure and extend east, reaching farthest at 95°. Near the vent the 8 cm line includes all three southern sites, but the mapped 12 cm at GS-FJ-13 exceeds the measured 8 cm. At intermediate scale it smooths the 23 cm Subashiri maximum to 11 cm. At full extent Midono and Shibanta in Oyama lie outside the 8 cm line despite beds of 12 and 13 cm. The 4 cm loop extends beyond the 2 cm bed at Gotemba. A 310° bearing gap and 62% extrapolated tail leave the width and volume poorly constrained. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Fuji, Subashiriguchi-Umagaeshi 1 eruption (Japan) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 17 of 17 accepted records. The largest gap between station bearings spans 310.0° clockwise from 133.6°. It accounts for **0.0345 km³ (47.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 20.5 cm at the vent. The nearest accepted site is 5.75 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.110 | 100.0% | 0 | — | 0.685 |
| Quadrants | 17 | 1.284 | 100.0% | 0 | — | 0.668 |
| Outer distance band | 5 | 1.104 | 100.0% | 0 | — | 0.709 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.06154 | 0.05836 | 18.32 | 0.05141 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0324 and 0.158 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
