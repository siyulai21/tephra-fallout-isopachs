# Glacier Peak, G eruption (USA)

**Eruption age** 13,710–13,410 cal yr BP · **Mapped fallout** Primary airfall of the Glacier Peak G eruption, including both beds at Marias Pass. [Dating reference](https://doi.org/10.1016/j.yqres.2008.11.003)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#glacier-peak-g/Single) · **85.09 km³** · 46 sections, including 43 complete logs and 3 lower bounds. The segmented exponential beyond 1.19 cm contributes 75.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 27 / 27 | 0.887 | 0.866 |
| Spatial blocks · minimum | 3 / 3 | 0.441 | 0.441 |
| Spatial blocks · range | 8 / 8 | 0.885 | 0.900 |
| Spatial blocks · upper | 8 / 8 | 0.621 | 0.564 |
| Outer quarter · measured | 6 / 6 | 0.660 | 0.837 |
| Outer quarter · range | 1 / 1 | 0.708 | 1.097 |
| Outer quarter · upper | 4 / 4 | 0.337 | 0.081 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Primary airfall of the Glacier Peak G eruption, including both beds at Marias Pass

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 46 observations · **82.01 km³ of bulk fallout** includes 18.93 km³ inside the 1.19 cm isopach and 63.08 km³ (76.9%) in the segmented exponential tail. The extended-perimeter screen retains 8 ranks. The outermost 8 set the initial slope. A single exponential fitted over one doubling gives 81.54 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 82.01 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/glacier-peak-g-reported.csv) · [Fitting CSV](../../data/inputs/glacier-peak-g-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#glacier-peak-g) · [Field provenance](../../data/audits/glacier-peak-g/provenance.json) · [Field audit and sensitivity](../../data/audits/glacier-peak-g/README.md)

[Phase observations](../../data/inputs/glacier-peak-g-phases.csv) · [46 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 43 complete, 3 partial

The 1–64 cm loops close and turn southeast, with little evidence west of the vent. Single reaches 1,888 km at 1 cm toward 116°, beyond the last site at 866 km and south of the Canadian observations. The signed survey reaches 1,804 km. Trinity alone constrains the thick end (169 cm observed, 70 cm fitted in Single). At Wildcat the 2.25 cm fit exceeds a 0.1 cm ceiling. Elkwater falls outside the 1 cm loop despite a 2 cm bed. Treat the southeast extension and bulk estimate as weakly constrained. About three quarters of each volume comes from extrapolation. **Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation.**

The 1 cm outer contour encloses 42 of 46 accepted records. The largest gap between station bearings spans 263.3° clockwise from 159.6°. It accounts for **9.71 km³ (11.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 135 cm at the vent. The nearest accepted site is 19.9 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.571 | 87.5% | 3 | 0.853 | 0.924 |
| Quadrants | 27 | 1.743 | 86.7% | 3 | 1.759 | 1.223 |
| Outer distance band | 6 | 1.207 | 100.0% | 0 | — | 0.700 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 45.75 | 83.69 | 1669 | 1669 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 22.5 and 106 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
