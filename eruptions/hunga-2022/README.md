# Hunga Tonga–Hunga Haʻapai

**Eruption age** 15 January 2022 · **Mapped fallout** Airfall · 63 positions including the late Nomuka-iki ash and a provisional western cap. [Dating reference](https://doi.org/10.1007/s00445-024-01744-6)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022/Single) · **3.628 km³** · 63 sections, including 56 complete logs and 7 lower bounds. The segmented exponential beyond 1.41 cm contributes 84.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

2 sections supply no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 38 / 51 | 0.145 | 0.145 |
| Spatial blocks · minimum | 4 / 7 | 0.000 | 0.000 |
| Spatial blocks · range | 3 / 4 | 1.130 | 1.065 |
| Spatial blocks · upper | 1 / 1 | 0.431 | 0.431 |
| Outer quarter · measured | 0 / 14 | — | — |
| Outer quarter · range | 0 / 1 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Airfall · 63 positions including the late Nomuka-iki ash and a provisional western cap

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 63 observations · **3.532 km³ of bulk fallout** includes 0.4904 km³ inside the 1.41 cm isopach and 3.042 km³ (86.1%) in the segmented exponential tail. The short-brackets screen retains 3 ranks. The outermost 3 set the initial slope. A single exponential fitted over one doubling gives 2.409 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.532 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hunga-2022-expanded-reported.csv) · [Fitting CSV](../../data/inputs/hunga-2022-expanded-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022) · [Field provenance](../../data/audits/hunga-2022/nomuka-provenance.json) · [Field audit and sensitivity](../../data/audits/hunga-2022/PHASES.md)

[Phase observations](../../data/inputs/hunga-2022-phases.csv) · [65 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 56 complete, 9 partial

Provisional. The 2 cm line hugs the main island cluster. The extrapolated 1 cm line encloses 62 of 63 sites and covers a wide ocean area. HT118 measures a late remnant. Its leverage on the short supported band warrants caution. **Limited contour support (short-brackets). More than half of the estimate depends on extrapolation.**

The 1 cm outer contour encloses 62 of 63 accepted records. The largest gap between station bearings spans 147.3° clockwise from 260.1°. It accounts for **0.171 km³ (4.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 3.31 cm at the vent. The nearest accepted site is 57 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 0.921 | 100.0% | 7 | 0.930 | 1.802 |
| Quadrants | 51 | 2.706 | 100.0% | 7 | 1.479 | 4.493 |
| Outer distance band | 15 | 0.621 | 100.0% | 0 | — | 0.468 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 4.814 | 2.412 | 446.4 | 1.72 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.45 and 28.9 km³. The model supplies no joint volume interval. The three alternatives use the **short-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
