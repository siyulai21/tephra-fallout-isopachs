# Kelud (Indonesia)

**Eruption age** 13–14 February 2014 · **Mapped fallout** Main pumice, early and late ash fall. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2017.03.002)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 148 observations · **0.3159 km³ of bulk fallout** includes 0.1222 km³ inside the 0.21 cm isopach and 0.1937 km³ (61.3%) in the segmented exponential tail. The quarter-perimeter screen retains 25 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3035 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3159 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kelud-2014-reported.csv) · [Fitting CSV](../../data/inputs/kelud-2014-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d20f38b3a117fcfb8bf0214430b62e3e8f83726/eruptions/kelud-2014/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kelud-2014/provenance.json) · [Field audit and sensitivity](../../data/audits/kelud-2014/README.md)

[Phase observations](../../data/inputs/kelud-2014-phases.csv) · [148 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 142 complete, 6 partial

The westward lobe narrows smoothly toward the vent. The half-centimetre tip extends well beyond the westernmost stations, while many lateral observations lie outside it. **More than half of the estimate depends on extrapolation. The 0.5 cm line encloses only 99/148 records.**

![Kelud (Indonesia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 99 of 148 accepted records. The largest gap between station bearings spans 41.7° clockwise from 143.6°. It accounts for **0.000518 km³ (0.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 38.3 cm at the vent. The nearest accepted site is 0.888 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 119 | 1.238 | 97.5% | 4 | 0.487 | 0.649 |
| Quadrants | 119 | 1.741 | 94.6% | 4 | 0.789 | 1.197 |
| Outer distance band | 19 | 1.243 | 100.0% | 1 | 0.594 | 0.817 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3257 | 0.3038 | 7.027 | 7.027 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.168 and 0.886 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
