# Fuji, Ginmeisui S-17′ eruption (Japan)

**Eruption age** c. 650 cal BCE · **Mapped fallout** S-17′ scoria fall and its summit Ginmeisui agglutinate, excluding S-17 and the Tsunokizawa lava flow. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-ginmeisui/Single) · **0.09594 km³** · 32 sections, including 29 complete logs and 3 lower bounds. The segmented exponential beyond 6.73 cm contributes 33.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 25 / 25 | 0.363 | 0.647 |
| Spatial blocks · minimum | 3 / 3 | 0.000 | 0.000 |
| Spatial blocks · range | 4 / 4 | 0.876 | 1.548 |
| Outer quarter · measured | 8 / 8 | 0.388 | 1.276 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

S-17′ scoria fall and its summit Ginmeisui agglutinate, excluding S-17 and the Tsunokizawa lava flow

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 32 observations · **0.09309 km³ of bulk fallout** includes 0.05987 km³ inside the 6.73 cm isopach and 0.03322 km³ (35.7%) in the segmented exponential tail. The extended-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.08932 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.09309 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-ginmeisui-reported.csv) · [Fitting CSV](../../data/inputs/fuji-ginmeisui-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-ginmeisui) · [Field provenance](../../data/audits/fuji-ginmeisui/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-ginmeisui/README.md)

[Phase observations](../../data/inputs/fuji-ginmeisui-phases.csv) · [32 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 3 partial

The 4–256 cm doubling contours close around the summit. The longest reach turns from 118° at 256 cm to 100° at 4 cm. The 4 cm loop stops at 21.5 km, short of Ōkurano at 27.7 km (4 cm observed, 1.7 cm fitted). Hōei rim and Loc. 123 also fit thin. Fujiyoshida fits thick. Coverage west of the summit is poor. The tail beyond 6.73 cm supplies 33% of the 0.09594 km³ Single estimate. Omitting the nine summit logs raises this to 0.1542 km³. Summit welding and the broad western closure limit volume inference. **Limited contour support (extended-perimeter).**

The 4 cm outer contour encloses 31 of 32 accepted records. The largest gap between station bearings spans 56.6° clockwise from 187.9°. It accounts for **0.00333 km³ (3.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 430 cm at the vent. The nearest accepted site is 0.293 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 25 | 0.971 | 100.0% | 3 | 0.792 | 0.415 |
| Quadrants | 25 | 1.144 | 100.0% | 3 | 0.775 | 0.484 |
| Outer distance band | 8 | 0.781 | 100.0% | 0 | — | 0.431 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.1672 | 0.09315 | 3.427 | 0.0911 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.0801 and 0.598 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
