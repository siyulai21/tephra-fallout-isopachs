# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Kurile Lake airfall including the northern Kurils and Magadan. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 66 observations · **83.45 km³ of bulk fallout** includes 55.65 km³ inside the 0.841 cm isopach and 27.8 km³ (33.3%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 76.77 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 83.45 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kurile-lake-ko-baikovo-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-baikovo-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko) · [Field provenance](../../data/audits/kurile-lake-ko/baikovo-provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [84 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 77 complete, 7 partial

The 1 cm loop contains 60 of 66 stations. The broad reach across the Sea of Okhotsk depends on sparse cores. Shumshu maps at 16.0 cm against 19. The field gives 1.06 cm at the Jack London Lake proxy against 3, and 1.70 cm at Kamenushka against 5–10. **Limited contour support (extended-perimeter).**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 60 of 66 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **8.77 km³ (10.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 179 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 50 | 1.693 | 91.7% | 5 | 1.158 | 1.263 |
| Quadrants | 50 | 2.162 | 93.8% | 5 | 1.455 | 2.337 |
| Outer distance band | 14 | 1.645 | 71.4% | 0 | — | 0.970 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko/Joint) | 99.99 | 10.0% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko/Subtotal) | 5.414 | 35.8% |
| [II](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko/II) | 5.414 | 35.8% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko/Unassigned) | 94.58 | 8.6% |

All 77 complete sections constrained unassigned fallout. 67 supplied positive differences for the initial shape. The fit adjusted the initial footprint. Unit II describes the Plinian package. The difference could include early Unit I, fine ash associated with Unit III and distal material inseparable from Unit II. Its large volume cannot identify a unique source.

The soft volume range is 41.72–166.9 km³, based on the published single field (83.45 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 38 / 66 | 0.666 | 0.740 |
| Outer quarter | 21 / 21 | 0.729 | 0.896 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 97.11 | 76.12 | 531.1 | 75.55 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 46.5 and 235 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
