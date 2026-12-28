# Raluan Scoria (New Britain, Papua New Guinea)

**Eruption age** ~6.9 ka (radiocarbon BP) · **Mapped fallout** Entire basaltic Raluan Scoria Fall Member. [Dating reference](https://doi.org/10.1007/s00445-015-0968-1)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#raluan-scoria/Single) · **0.2012 km³** · 26 sections, including 24 complete logs and 2 lower bounds. The segmented exponential beyond 9.51 cm contributes 11.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 24 / 24 | 0.441 | 0.550 |
| Spatial blocks · minimum | 2 / 2 | 1.253 | 1.253 |
| Outer quarter · measured | 7 / 7 | 0.199 | 0.921 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.

### Joint SPS by phase

The joint fit uses bed constraints as well as section totals and bounds. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the join |
|---|---:|---:|
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#raluan-scoria/Joint) | 0.183 | 13.3% |
| [RS](https://siyulai21.github.io/tephra-fallout-isopachs/#raluan-scoria/RS) | 0.183 | 13.3% |

No separate excess map is supported. A subtotal can omit fallout. The RS field represents the full scoria fall as one package. No separate positive differences support a further map.

The joint section fit adjusted reach and amounts. Select section totals on a phase map to see each contribution.

The soft volume range is 0.1006–0.4024 km³, based on the whole-section single field (0.2012 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 24 / 24 | 0.540 | 0.550 |
| Outer quarter | 7 / 7 | 0.863 | 0.921 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#raluan-scoria/Survey) · Entire basaltic Raluan Scoria Fall Member

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 26 observations · **0.1619 km³ of bulk fallout** includes 0.1408 km³ inside the 9.51 cm isopach and 0.0211 km³ (13.0%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.1601 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1619 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/raluan-scoria-reported.csv) · [Fitting CSV](../../data/inputs/raluan-scoria-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#raluan-scoria) · [Field provenance](../../data/audits/raluan-scoria/provenance.json) · [Field audit and sensitivity](../../data/audits/raluan-scoria/README.md)

[Phase observations](../../data/inputs/raluan-scoria-phases.csv) · [26 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 24 complete, 2 partial

The tight eastern edge tracks the coastline and the contours open west-southwest. Most sites lie south of the inferred axis, leaving the northern flank poorly sampled. **Sparse training data required radial predictions in 1 held-out fold.**

![Raluan Scoria (New Britain, Papua New Guinea) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 25 of 26 accepted records. The largest gap between station bearings spans 291.2° clockwise from 285.9°. It accounts for **0.0522 km³ (32.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 723 cm at the vent. The nearest accepted site is 2.49 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 0.910 | 100.0% | 2 | 1.650 | 0.523 |
| Quadrants | 24 | 1.155 | 100.0% | 2 | 0.714 | 0.511 |
| Outer distance band | 7 | 0.667 | 100.0% | 0 | — | 0.328 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2259 | 0.1627 | 0.1844 | 0.1844 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.119 and 0.612 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
