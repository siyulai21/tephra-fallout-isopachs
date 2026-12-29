# Sakurajima, Tenpyō-hōji (P4), southern Kyushu

**Eruption age** 764–766 CE · **Mapped fallout** P4 (Sz-Tk1) lower, middle and upper pumice and ash fall, excluding cone surges and lava. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-tenpyo-hoji/Single) · **0.1012 km³** · 23 sections, including 22 complete logs and 1 lower bound. The segmented exponential beyond 9.51 cm contributes 72.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 22 / 22 | 0.434 | 0.449 |
| Spatial blocks · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 6 / 6 | 0.442 | 0.493 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P4 (Sz-Tk1) lower, middle and upper pumice and ash fall, excluding cone surges and lava

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 23 observations · **0.1102 km³ of bulk fallout** includes 0.04305 km³ inside the 5.66 cm isopach and 0.0671 km³ (60.9%) in the segmented exponential tail. The sparse-brackets screen retains 8 ranks. The outermost 8 set the initial slope. A single exponential fitted over one doubling gives 0.09456 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1102 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-tenpyo-hoji-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-tenpyo-hoji-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-tenpyo-hoji) · [Field provenance](../../data/audits/sakurajima-tenpyo-hoji/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-tenpyo-hoji/README.md)

[Phase observations](../../data/inputs/sakurajima-tenpyo-hoji-phases.csv) · [23 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 22 complete, 1 partial

Two nested survey loops at 8 and 16 cm close around Nabeyama and extend ESE. The inner loop encloses only four of nine beds at least 16 cm thick. The outer loop contains two 5 cm sections and passes just inside the 2 cm point at 17 km. The 5 cm excavation farther east falls outside both loops. The 309° gap contains 44.7% of survey volume and the tail supplies 60.9%. Single depends even more on the distal continuation (72.7%). **Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

The 8 cm outer contour encloses 21 of 23 accepted records. The largest gap between station bearings spans 309.1° clockwise from 148.0°. It accounts for **0.0493 km³ (44.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 30.8 cm at the vent. The nearest accepted site is 5.43 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 22 | 0.976 | 95.0% | 1 | 0.111 | 0.458 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 6 | 1.058 | 100.0% | 0 | — | 0.450 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.1132 | 0.09918 | 53.55 | 0.0959 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0553 and 0.355 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
