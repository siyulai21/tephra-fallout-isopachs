# Whakamaru, Rangitawa Tephra (New Zealand)

**Eruption age** 349 ± 4 ka · **Mapped fallout** Crystal-rich basal fall and all later Rangitawa ash, including the Kohioawa sequence. [Dating reference](https://doi.org/10.1130/B30891.1)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 36 observations · **808.3 km³ of bulk fallout** includes 482.7 km³ inside the 9.51 cm isopach and 325.6 km³ (40.3%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 804.8 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 808.3 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/whakamaru-rangitawa-reported.csv) · [Fitting CSV](../../data/inputs/whakamaru-rangitawa-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa) · [Field provenance](../../data/audits/whakamaru-rangitawa/provenance.json) · [Field audit and sensitivity](../../data/audits/whakamaru-rangitawa/README.md)

[Phase observations](../../data/inputs/whakamaru-rangitawa-phases.csv) · [36 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 7 partial

Seven closed levels turn from ENE toward ESE with no flagged bends. Near source the 256 cm line reaches the two Bay of Plenty minima yet misses both 350 cm measurements. At regional scale the 64 and 128 cm lines include the thick sites but smooth the steep westward falloff. At full extent 4 cm misses RC9-114 and the northwest 25 cm bed at DSDP 591. Its geographic holdout median is only 0.011 cm. The northward 71° gap and 40% extrapolated tail warrant caution even with full measured coverage.

![Whakamaru, Rangitawa Tephra (New Zealand) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 33 of 36 accepted records. The largest gap between station bearings spans 71.2° clockwise from 330.2°. It accounts for **105 km³ (12.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 830 cm at the vent. The nearest accepted site is 102 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.436 | 100.0% | 7 | 1.109 | 0.986 |
| Quadrants | 27 | 1.847 | 100.0% | 7 | 1.334 | 1.547 |
| Outer distance band | 8 | 1.483 | 100.0% | 0 | — | 1.191 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Joint) | 1050 | 53.2% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Subtotal) | 409.2 | 38.5% |
| [Basal](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Basal) | 71.02 | 21.4% |
| [Later](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Later) | 338.2 | 42.1% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Unassigned) | 641.1 | 62.6% |

All 29 complete sections constrained unassigned fallout. 21 supplied positive differences for the initial shape. The proposed change did not improve the regularized joint fit. Ten logs distinguish the crystal-rich base from later fallout. The latter combines multiple pulses, including the thick coastal sequence. The large eastward unassigned field reflects unresolved distal ash and weak offshore constraints. Only seven of 27 measured sections could be scored in spatial blocks.

The soft volume range is 404.2–1617 km³, based on the published single field (808.3 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 7 / 27 | 1.522 | 0.590 |
| Outer quarter | 8 / 8 | 2.342 | 1.191 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 2660 | 874.4 | 2084 | 1947 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.17e+03 and 6.79e+03 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
