# Corbetti (Ethiopia)

**Eruption age** 1.2–1.6 ka BP · **Mapped fallout** Wendo Koshe Younger Pumice and its distal ash. [Dating reference](https://doi.org/10.1016/j.quascirev.2025.109685)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 44 observations · **3.267 km³ of bulk fallout** includes 1.985 km³ inside the 2 cm isopach and 1.281 km³ (39.2%) in the segmented exponential tail. The quarter-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.093 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.267 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/corbetti-wkyp-reported.csv) · [Fitting CSV](../../data/inputs/corbetti-wkyp-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#corbetti-wkyp) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b07c29e283b5d4141260e5f30dfc4a0275aea4cb/eruptions/corbetti-wkyp/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/corbetti-wkyp/provenance.json) · [Field audit and sensitivity](../../data/audits/corbetti-wkyp/README.md)

[Phase observations](../../data/inputs/corbetti-wkyp-phases.csv) · [44 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 31 complete, 13 partial

The proximal contours extend east from the vent. The wide 2 cm oval encloses both lakes and much unsampled ground beyond the dense central cluster.

![Corbetti (Ethiopia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 40 of 44 accepted records. The largest gap between station bearings spans 98.6° clockwise from 244.7°. It accounts for **0.292 km³ (8.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 445 cm at the vent. The nearest accepted site is 2.11 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 1.419 | 94.1% | 8 | 0.354 | 0.893 |
| Quadrants | 34 | 1.743 | 98.6% | 8 | 0.305 | 1.769 |
| Outer distance band | 9 | 1.697 | 100.0% | 0 | — | 2.272 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#corbetti-wkyp/Joint) | 1.004 | 18.6% |
| [WKYP](https://siyulai21.github.io/tephra-fallout-isopachs/#corbetti-wkyp/WKYP) | 1.004 | 18.6% |

No separate excess map is supported. A subtotal can omit fallout. Only the WKYP package is mapped. Four positive differences cannot establish the separate distribution of distal ash. The subtotal is less than half the single-field volume.

The soft volume range is 1.633–6.533 km³, based on the published single field (3.267 km³). It applies once to the sum.

**Extrapolation warning.** The sum is 0.31 times the reference and falls outside this range.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 29 / 29 | 1.930 | 0.934 |
| Outer quarter | 5 / 5 | 5.290 | 4.117 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 7.303 | 3.215 | 16.99 | 16.99 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3.17 and 21.1 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
