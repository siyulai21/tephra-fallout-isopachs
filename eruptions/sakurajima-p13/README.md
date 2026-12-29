# Sakurajima, Takatoge 3 (P13), southern Kyushu

**Eruption age** 10.6 cal ka BP · **Mapped fallout** Whole Kitadake fallout from normally graded P13a through reversely graded P13b and finer P13c. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p13/Single) · **0.4762 km³** · 80 sections, including 78 complete logs and 2 lower bounds. The segmented exponential beyond 11.3 cm contributes 33.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 76 / 76 | 0.806 | 0.849 |
| Spatial blocks · minimum | 2 / 2 | 0.730 | 0.830 |
| Spatial blocks · upper | 2 / 2 | 0.000 | 0.000 |
| Outer quarter · measured | 20 / 20 | 0.531 | 0.564 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Whole Kitadake fallout from normally graded P13a through reversely graded P13b and finer P13c

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 80 observations · **0.4604 km³ of bulk fallout** includes 0.2945 km³ inside the 11.3 cm isopach and 0.1658 km³ (36.0%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4189 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4604 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p13-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p13-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p13) · [Field provenance](../../data/audits/sakurajima-p13/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p13/README.md)

[Phase observations](../../data/inputs/sakurajima-p13-phases.csv) · [80 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 78 complete, 2 partial

Four nested loops extend southeast across Kagoshima Bay. The survey’s 8 cm line reaches 37 km at 132°, beyond the 26 km observation limit, yet misses the 13 cm northern bed at 149. The 64 cm line misses seven of twelve thick sites. The 181° unsampled sector carries 28% of survey volume. The tail contributes 36% of the survey and 34% of Single. Removing the three northwest sections drops Single from 0.476 to 0.357 km³. Power-law tails give 10.5 km³ with the quarter-perimeter screen and 70.9 km³ with the survey-majority screen. Both are dominated by extrapolation.

The 8 cm outer contour encloses 78 of 80 accepted records. The largest gap between station bearings spans 180.7° clockwise from 139.6°. It accounts for **0.129 km³ (27.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 157 cm at the vent. The nearest accepted site is 6.82 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 76 | 1.108 | 97.1% | 2 | 1.038 | 0.867 |
| Quadrants | 76 | 1.771 | 98.2% | 2 | 1.152 | 1.492 |
| Outer distance band | 20 | 0.960 | 100.0% | 0 | — | 0.548 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.5373 | 0.4221 | 10.52 | 0.4034 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.292 and 1.62 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
