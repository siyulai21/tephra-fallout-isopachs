# Sakurajima, Sueyoshi (P11), southern Kyushu

**Eruption age** 8.0 cal ka BP · **Mapped fallout** Whole Sueyoshi fallout from Kitadake, including basal pumice, mixed ash and lapilli, and coarse upper fall. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p11/Single) · **0.4456 km³** · 56 sections, including 55 complete logs and 1 lower bound. The segmented exponential beyond 11.3 cm contributes 31.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 51 / 51 | 0.504 | 0.505 |
| Spatial blocks · minimum | 1 / 1 | 0.000 | 0.000 |
| Spatial blocks · range | 2 / 2 | 0.111 | 0.111 |
| Spatial blocks · upper | 2 / 2 | 0.368 | 0.368 |
| Outer quarter · measured | 12 / 12 | 0.512 | 0.529 |
| Outer quarter · upper | 2 / 2 | 0.095 | 0.037 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Whole Sueyoshi fallout from Kitadake, including basal pumice, mixed ash and lapilli, and coarse upper fall

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 56 observations · **0.4508 km³ of bulk fallout** includes 0.3019 km³ inside the 11.3 cm isopach and 0.1489 km³ (33.0%) in the segmented exponential tail. The extended-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4148 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4508 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p11-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p11-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p11) · [Field provenance](../../data/audits/sakurajima-p11/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p11/README.md)

[Phase observations](../../data/inputs/sakurajima-p11-phases.csv) · [56 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 55 complete, 1 partial

All six loops nest about Kitadake and extend ENE across Kagoshima Bay. The 256 cm loop encloses the ~450 cm flank bed. The 128 cm loop misses the 130 cm Shinjima bed. The 8 cm line reaches 51 km at 075°, past the last quantitative site at 41 km, yet misses 30 cm at Loc. 54 ESE. The 295° unsampled sector carries 22% of survey volume. The extended-perimeter tail contributes 33% of survey volume and 32% of Single. Omitting excavations raises Single from 0.446 to 0.618 km³. **Limited contour support (extended-perimeter).**

The 8 cm outer contour encloses 54 of 56 accepted records. The largest gap between station bearings spans 294.5° clockwise from 111.8°. It accounts for **0.101 km³ (22.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 614 cm at the vent. The nearest accepted site is 2.68 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 0.909 | 98.2% | 1 | 0.133 | 0.501 |
| Quadrants | 51 | 1.503 | 87.5% | 1 | 0.613 | 0.848 |
| Outer distance band | 12 | 0.938 | 91.7% | 0 | — | 0.507 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.5103 | 0.4135 | 9.937 | 0.4745 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.288 and 1.52 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
