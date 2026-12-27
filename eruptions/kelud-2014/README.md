# Kelud (Indonesia)

**Eruption age** 13–14 February 2014 · **Mapped fallout** Main pumice, early and late ash fall. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2017.03.002)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 148 observations · **0.317 km³ of bulk fallout** includes 0.1738 km³ inside the 0.105 cm isopach and 0.1432 km³ (45.2%) in the segmented exponential tail. The extended-perimeter screen retains 29 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2666 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.317 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kelud-2014-reported.csv) · [Fitting CSV](../../data/inputs/kelud-2014-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d20f38b3a117fcfb8bf0214430b62e3e8f83726/eruptions/kelud-2014/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kelud-2014/provenance.json) · [Field audit and sensitivity](../../data/audits/kelud-2014/README.md)

[Phase observations](../../data/inputs/kelud-2014-phases.csv) · [148 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 142 complete, 6 partial

The westward lobe narrows smoothly toward the vent. The half-centimetre tip extends well beyond the westernmost stations, while many lateral observations lie outside it. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 99/148 records.**

![Kelud (Indonesia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 99 of 148 accepted records. The largest gap between station bearings spans 41.7° clockwise from 143.6°. It accounts for **0.000517 km³ (0.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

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

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014/Joint) | 0.3254 | 66.1% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014/Subtotal) | 0.02596 | 69.0% |
| [B](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014/B) | 0.02596 | 69.0% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014/Unassigned) | 0.2995 | 65.9% |

All 142 complete sections constrained unassigned fallout. 115 supplied positive differences for the initial shape. The fit adjusted the initial footprint. The B pumice map leaves earlier and later fine ash unresolved. Ash from column collapse and uncertainty in the B footprint could both contribute to the excess. The 1 cm joint contour reaches two thick western sites missed by B alone. It also covers N81, U67 and U68 to the north, where only 0.1–0.5 cm was reported. B alone is already too thick at these three sites.

The soft volume range is 0.1585–0.6339 km³, based on the published single field (0.317 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 87 / 119 | 0.743 | 0.628 |
| Outer quarter | 19 / 19 | 1.100 | 0.817 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3257 | 0.2783 | 6.041 | 6.041 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.168 and 0.886 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
