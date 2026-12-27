# Montagne Pelée P1 (Martinique, France)

**Eruption age** c. 1300 CE · **Mapped fallout** Basal phreatic ash BU1 and both Plinian pumice falls P1A and P1C. [Dating reference](https://doi.org/10.1007/s00445-012-0655-4)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 68 observations · **0.2303 km³ of bulk fallout** includes 0.1293 km³ inside the 26.9 cm isopach and 0.101 km³ (43.8%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2073 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2303 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/pelee-p1-reported.csv) · [Fitting CSV](../../data/inputs/pelee-p1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#pelee-p1) · [Field provenance](../../data/audits/pelee-p1/provenance.json) · [Field audit and sensitivity](../../data/audits/pelee-p1/README.md)

[Phase observations](../../data/inputs/pelee-p1-phases.csv) · [68 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 5 complete, 63 partial

The smooth southwest lobe extends well offshore. The 16 cm line encloses 63 of 68 sites and reaches 21.8 km at 232.5°, missing four minima. The 32 cm line misses MP-29 on the eastern flank and four minima. Six minima fall outside 64 cm, including T28–31 in the south. The 128 cm line contains all 14 qualifying sites. The small 256 cm loop hugs the summit and misses both MP-10 (179 cm mapped against 268–282) and MP-77 (139 against 680). The 87° gap to the east limits interpretation of that flank. About 85% of the direct median integral lies outside the station hull and 81% beyond the farthest station. The segmented estimate assigns 44% to the tail. The direct integral is nearly twice as large and the power law gives 29 km³. Treat the bulk estimate as provisional. Only four local totals test measured prediction and all 17 outer tests are minima.

![Montagne Pelée P1 (Martinique, France) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 16 cm outer contour encloses 63 of 68 accepted records. The largest gap between station bearings spans 87.2° clockwise from 35.9°. It accounts for **0.00493 km³ (2.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 362 cm at the vent. The nearest accepted site is 1.38 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 4 | 1.472 | 100.0% | 63 | 0.781 | 0.786 |
| Quadrants | 4 | 1.551 | 83.3% | 63 | 0.916 | 0.732 |
| Outer distance band | 0 | — | — | 17 | 0.774 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#pelee-p1/Joint) | 0.3299 | 63.8% |
| [P1A](https://siyulai21.github.io/tephra-fallout-isopachs/#pelee-p1/P1A) | 0.293 | 65.0% |
| [P1C](https://siyulai21.github.io/tephra-fallout-isopachs/#pelee-p1/P1C) | 0.03687 | 54.0% |

No separate excess map is supported. A subtotal can omit fallout. Only one positive location remains after P1A and P1C. Limits on basal ash cannot define another dispersal direction.

The soft volume range is 0.1151–0.4605 km³, based on the published single field (0.2303 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 4 / 4 | 0.722 | 0.672 |
| Outer quarter | 0 / 0 | — | — |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.4526 | 0.2106 | 29.37 | 0.2049 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.177 and 1.82 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
