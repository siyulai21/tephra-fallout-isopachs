# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** MB2 fallout in Patagonia including Lakes Tamar and Stewart and the fjord cores. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2/Single) · **11.46 km³** · 35 sections, including 34 complete logs and 1 lower bound. The segmented exponential beyond 2.38 cm contributes 74.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 25 / 30 | 0.584 | 0.586 |
| Spatial blocks · minimum | 0 / 1 | — | — |
| Spatial blocks · range | 2 / 4 | 0.000 | 0.000 |
| Outer quarter · measured | 9 / 9 | 0.497 | 0.517 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2/Survey) · MB2 fallout in Patagonia including Lakes Tamar and Stewart and the fjord cores

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 35 observations · **12.22 km³ of bulk fallout** includes 2.932 km³ inside the 2.38 cm isopach and 9.287 km³ (76.0%) in the segmented exponential tail. The sparse-brackets screen retains 7 ranks. The outermost 7 set the initial slope. A single exponential fitted over one doubling gives 9.897 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 12.22 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/monte-burney-mb2-basin-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-basin-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/basin-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/basin.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [35 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 34 complete, 1 partial

The 2 cm contour encloses all 35 sites along the southeastern sector. The map gives about 3.7 cm at both Stewart marks against about 1.5 cm in each core. The symbols overlap at map scale. Shared lake processes and a long extrapolated tail limit confidence in the total. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 35 of 35 accepted records. The largest gap between station bearings spans 260.7° clockwise from 202.9°. It accounts for **1.49 km³ (12.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 11 cm at the vent. The nearest accepted site is 40.4 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 30 | 1.062 | 100.0% | 1 | 1.468 | 0.563 |
| Quadrants | 30 | 1.719 | 100.0% | 1 | 0.990 | 1.180 |
| Outer distance band | 9 | 0.959 | 100.0% | 0 | — | 0.498 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 8.459 | 9.816 | 1215 | 10.63 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.48 and 22 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
