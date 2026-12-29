# Misti, Sacarosa (Arequipa, Peru)

**Eruption age** 38.5–32.4 ka cal BP · **Mapped fallout** Sacarosa (D1) fallout, including the fine lower and coarser upper packages. [Dating reference](https://doi.org/10.1007/s00445-023-01654-z)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#misti-sacarosa/Single) · **0.4594 km³** · 40 sections, including 27 complete logs and 13 lower bounds. The segmented exponential beyond 45.3 cm contributes 40.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 18 / 27 | 0.246 | 0.246 |
| Spatial blocks · minimum | 12 / 13 | 0.022 | 0.022 |
| Outer quarter · measured | 0 / 9 | — | — |
| Outer quarter · minimum | 0 / 1 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Sacarosa (D1) fallout, including the fine lower and coarser upper packages

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 40 observations · **0.4803 km³ of bulk fallout** includes 0.1968 km³ inside the 38.1 cm isopach and 0.2835 km³ (59.0%) in the segmented exponential tail. The limited-perimeter screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 0.392 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4803 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/misti-sacarosa-reported.csv) · [Fitting CSV](../../data/inputs/misti-sacarosa-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#misti-sacarosa) · [Field provenance](../../data/audits/misti-sacarosa/provenance.json) · [Field audit and sensitivity](../../data/audits/misti-sacarosa/README.md)

[Phase observations](../../data/inputs/misti-sacarosa-phases.csv) · [40 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 27 complete, 13 partial

The 32 cm line reaches 24.4 km WSW and separates the 24 cm western outcrop from all thicker readings. The 64 cm line misses 13 of 20 thick measurements, particularly on the western traverse. No site samples the inner 8.6 km. The 308° bearing gap includes 42% of mapped volume. The segmented tail supplies 59%. Without the five westernmost sites the tail has no supported estimate. The southern block predicts 43 cm against 114 at H37 despite 100% geographic coverage at 95%. The 45 km³ power-law extrapolation is unstable. Distal fine ash remains unconstrained. **Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

The 32 cm outer contour encloses 39 of 40 accepted records. The largest gap between station bearings spans 308.0° clockwise from 286.4°. It accounts for **0.2 km³ (41.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 195 cm at the vent. The nearest accepted site is 8.63 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 0.803 | 100.0% | 13 | 0.340 | 0.474 |
| Quadrants | 27 | 0.952 | 100.0% | 13 | 0.463 | 0.532 |
| Outer distance band | 9 | 0.598 | 100.0% | 1 | 0.001 | 0.203 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3777 | 0.3923 | 45.08 | 0.3609 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.208 and 0.947 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
