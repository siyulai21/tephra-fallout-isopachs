# Cape Tripiti (Santorini, Greece)

**Eruption age** ca. 27.5 ka BP · **Mapped fallout** Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti/Single) · **1.388 km³** · 9 sections, including 7 complete logs and 2 lower bounds. The segmented exponential beyond 4.76 cm contributes 33.4%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

**Few bounded sections.** Fewer than eight measurements or intervals constrain the sequence. Volume is sensitive to assumptions about missing thickness.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 0 / 7 | — | — |
| Spatial blocks · minimum | 0 / 2 | — | — |
| Outer quarter · measured | 0 / 3 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti/Survey) · Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4)

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 9 observations · **1.559 km³ of bulk fallout** includes 0.8274 km³ inside the 3.36 cm isopach and 0.7314 km³ (46.9%) in the segmented exponential tail. The sparse-brackets screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.456 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.559 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cape-tripiti-iodp398-reported.csv) · [Fitting CSV](../../data/inputs/cape-tripiti-iodp398-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-tripiti) · [Field provenance](../../data/audits/cape-tripiti/iodp398-provenance.json) · [Field audit and sensitivity](../../data/audits/cape-tripiti/iodp398.md)

[Phase observations](../../data/inputs/cape-tripiti-phases.csv) · [9 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 7 complete, 2 partial

The 2 cm outline encloses all nine sites. U1600A constrains the ridge to the northeast but its CA5 correlation remains tentative. The broad southern arc has few controls. Omitting the ridge bed raises the survey estimate by about 7%. **Sparse training data required radial predictions in 6 held-out folds. Limited contour support (sparse-brackets).**

![Cape Tripiti (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 9 of 9 accepted records. The largest gap between station bearings spans 131.3° clockwise from 152.1°. It accounts for **0.155 km³ (9.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 153 cm at the vent. The nearest accepted site is 4.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.595 | 100.0% | 0 | — | 0.798 |
| Quadrants | 4 | 1.998 | 100.0% | 0 | — | 1.541 |
| Outer distance band | 3 | 1.573 | 100.0% | 0 | — | 0.896 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.646 | 1.471 | 30.9 | 30.9 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.806 and 4.83 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
