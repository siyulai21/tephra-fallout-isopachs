# Whakamaru, Rangitawa Tephra (New Zealand)

**Eruption age** 349 ± 4 ka · **Mapped fallout** Crystal-rich basal fall and all later Rangitawa ash, including the Kohioawa sequence. [Dating reference](https://doi.org/10.1130/B30891.1)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 37 observations · **867.2 km³ of bulk fallout** includes 511.2 km³ inside the 8 cm isopach and 356.1 km³ (41.1%) in the segmented exponential tail. The quarter-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 873 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 867.2 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/whakamaru-rangitawa-wu-reported.csv) · [Fitting CSV](../../data/inputs/whakamaru-rangitawa-wu-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa) · [Field provenance](../../data/audits/whakamaru-rangitawa/wu-provenance.json) · [Field audit and sensitivity](../../data/audits/whakamaru-rangitawa/README.md)

[Phase observations](../../data/inputs/whakamaru-rangitawa-phases.csv) · [37 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 7 partial

The 4 cm line encloses 34 of 37 sites and extends east across an unsampled ocean sector. The 256 cm line misses both 350 cm measurements. At PS75/100-4 the field gives 7.3 cm against a diffuse 2 cm bed. At DSDP 591 it gives 2 cm against 25 cm. The poorly constrained outer tail supplies 41% of the estimate.

![Whakamaru, Rangitawa Tephra (New Zealand) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 34 of 37 accepted records. The largest gap between station bearings spans 71.2° clockwise from 330.2°. It accounts for **116 km³ (13.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 775 cm at the vent. The nearest accepted site is 102 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 28 | 1.476 | 100.0% | 7 | 1.157 | 1.066 |
| Quadrants | 28 | 1.921 | 100.0% | 7 | 1.406 | 1.629 |
| Outer distance band | 9 | 1.707 | 100.0% | 0 | — | 1.184 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Joint) | 1013 | 49.8% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Subtotal) | 414.6 | 38.5% |
| [Basal](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Basal) | 71.6 | 21.4% |
| [Later](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Later) | 343 | 42.1% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa/Unassigned) | 598.7 | 57.7% |

All 30 complete sections constrained unassigned fallout. 22 supplied positive differences for the initial shape. The proposed change did not improve the regularized joint fit. Ten logs separate the crystal-rich base from later fallout. The latter combines several pulses. The 2 cm bed at PS75/100-4 constrains undivided ash south of the main axis. Only eight of 28 measured sections could be scored in spatial blocks. The large offshore remainder has weak support.

The soft volume range is 433.6–1734 km³, based on the published single field (867.2 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 8 / 28 | 1.374 | 0.792 |
| Outer quarter | 9 / 9 | 2.188 | 1.183 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 2435 | 954.9 | 1945 | 1945 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.08e+03 and 6.24e+03 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
