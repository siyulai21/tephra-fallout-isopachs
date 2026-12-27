# Taupō, Ōruanui eruption (New Zealand)

**Eruption age** c. 25.6 cal ka BP · **Mapped fallout** Ōruanui fall units 1–10 and undivided Kawakawa Tephra. [Dating reference](https://doi.org/10.1038/s41598-017-11758-0)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 52 observations · **186.8 km³ of bulk fallout** includes 135.4 km³ inside the 3.36 cm isopach and 51.35 km³ (27.5%) in the segmented exponential tail. The quarter-perimeter screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 175.6 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 186.8 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/taupo-oruanui-reported.csv) · [Fitting CSV](../../data/inputs/taupo-oruanui-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui) · [Field provenance](../../data/audits/taupo-oruanui/provenance.json) · [Field audit and sensitivity](../../data/audits/taupo-oruanui/README.md)

[Phase observations](../../data/inputs/taupo-oruanui-phases.csv) · [52 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 31 complete, 21 partial

All six loops close without sharp turns. Near the lake the 64 cm line extends only 39 km and misses all three measured beds that thick, plus five of six qualifying minima. The eastern thick fall is too subdued. At intermediate scale the surface gives 54 cm at Wilson 2030 (177 cm), yet 23 cm at offshore S938 (3 cm). At full extent it follows the southeast dispersal but gives only 6.5–6.7 cm at the three 10–19 cm Chatham beds. The 2 cm loop reaches 1,300 km and crosses poorly sampled ocean. The largest directional gap is 63° to the northwest. Withholding the outer band covers all twelve measured beds with wide intervals, including 0.45–35 cm at Waitaha. Removing the cores raises bulk volume from 187 to 517 km³. Treat the map as a reconstruction of preserved thickness, sensitive to marine compaction, erosion and fitting partial sections at their minima.

![Taupō, Ōruanui eruption (New Zealand) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 51 of 52 accepted records. The largest gap between station bearings spans 62.7° clockwise from 291.1°. It accounts for **3.67 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 67 cm at the vent. The nearest accepted site is 16.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 28 | 1.606 | 97.7% | 21 | 0.716 | 0.992 |
| Quadrants | 28 | 1.536 | 100.0% | 21 | 0.806 | 0.975 |
| Outer distance band | 12 | 1.345 | 100.0% | 1 | 0.254 | 0.699 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/Joint) | 322.5 | 45.8% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/Subtotal) | 274.2 | 50.5% |
| [F10](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F10) | 107.8 | 46.1% |
| [F3](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F3) | 6.885 | 43.3% |
| [F5](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F5) | 7.15 | 41.6% |
| [F6](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F6) | 4.238 | 44.3% |
| [F7](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F7) | 10.32 | 57.8% |
| [F8](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F8) | 25.08 | 27.8% |
| [F9](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/F9) | 112.7 | 60.4% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui/Unassigned) | 48.38 | 18.7% |

All 31 complete sections constrained unassigned fallout. 15 supplied positive differences for the initial shape. The fit adjusted the initial footprint. Seven units support separate maps. The thick F8 east of Taupō and widespread F9 and F10 have different footprints. F1, F2 and F4 remain in the section evidence. Erosion of F10 and mixed proximal F3 obscure the full sequence. Excess can reflect preservation and marine compression as well as unassigned fallout. The joint sum is sensitive to the very sparse distal phase ties.

The soft volume range is 93.4–373.6 km³, based on the published single field (186.8 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 28 / 28 | 1.005 | 0.884 |
| Outer quarter | 12 / 12 | 0.952 | 0.698 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 323.5 | 177.1 | 994.7 | 165 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 146 and 1.09e+03 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
