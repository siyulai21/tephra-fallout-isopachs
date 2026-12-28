# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** MB2 fallout in Patagonia including Lakes Tamar and Stewart and the fjord cores. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2/Single) · **12.85 km³** · 34 sections, including 33 complete logs and 1 lower bound. The segmented exponential beyond 3.36 cm contributes 84.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 29 / 29 | 0.552 | 0.553 |
| Spatial blocks · minimum | 1 / 1 | 0.827 | 0.827 |
| Spatial blocks · range | 4 / 4 | 0.143 | 0.143 |
| Outer quarter · measured | 9 / 9 | 0.474 | 0.485 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2/Survey) · MB2 fallout in Patagonia including Lakes Tamar and Stewart and the fjord cores

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 34 observations · **14.01 km³ of bulk fallout** includes 3.338 km³ inside the 2.38 cm isopach and 10.67 km³ (76.2%) in the segmented exponential tail. The sparse-brackets screen retains 7 ranks. The outermost 7 set the initial slope. A single exponential fitted over one doubling gives 11.08 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 14.01 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/monte-burney-mb2-tamar-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-tamar-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/tamar-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/TAMAR.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [34 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 33 complete, 1 partial

The 2 cm outline extends southeast and encloses 34 of 34 sites. Southwest of the vent the model gives 3.35 cm at Lake Tamar, above the 0.6–1.9 cm log range. This single interval lowers volume by about 21%. The southern extrapolation and lake focusing remain important uncertainties. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 34 of 34 accepted records. The largest gap between station bearings spans 260.7° clockwise from 202.9°. It accounts for **1.54 km³ (11.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 10 cm at the vent. The nearest accepted site is 40.4 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 29 | 1.051 | 100.0% | 1 | 1.396 | 0.543 |
| Quadrants | 29 | 1.693 | 100.0% | 1 | 0.990 | 1.172 |
| Outer distance band | 9 | 0.935 | 100.0% | 0 | — | 0.478 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 9.166 | 11.08 | 1457 | 9.769 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.8 and 24.4 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
