# Veiðivötn, 1477 CE

**Eruption age** 1477 CE · **Mapped fallout** Basaltic primary fallout across units. [Dating reference](https://doi.org/10.1007/s00445-026-01966-w)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#veidivotn-1477/Single) · **10.64 km³** · 42 sections, including 36 complete logs and 6 lower bounds. The segmented exponential beyond 1.68 cm contributes 34.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 21 / 21 | 0.672 | 0.783 |
| Spatial blocks · minimum | 6 / 6 | 0.362 | 0.362 |
| Spatial blocks · range | 14 / 14 | 0.304 | 0.347 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 8 / 8 | 0.515 | 0.574 |
| Outer quarter · range | 3 / 3 | 0.034 | 0.034 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Basaltic primary fallout across units

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 43 observations · **8.544 km³ of bulk fallout** includes 4.029 km³ inside the 1.68 cm isopach and 4.516 km³ (52.9%) in the segmented exponential tail. The extended-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 8.453 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 8.544 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-reported.csv) · [Fitting CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#veidivotn-1477) · [Field provenance](../../data/audits/veidivotn-1477/provenance.json)

[Phase observations](../../data/inputs/veidivotn-1477-phases.csv) · [43 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 36 complete, 7 partial

The small inner fan opens eastward. The 1 cm contour reaches 516 km and encloses 41 of 43 records, including all 21 measured beds at least 1 cm thick. Its offshore tip and northern shoulder have little direct support. The 1.68 cm join leaves over half the volume extrapolated. **Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation.**

The 1 cm outer contour encloses 41 of 43 accepted records. The largest gap between station bearings spans 138.8° clockwise from 164.9°. It accounts for **0.114 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 876 cm at the vent. The nearest accepted site is 5.48 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 21 | 1.577 | 84.4% | 5 | 1.420 | 0.937 |
| Quadrants | 21 | 2.109 | 91.7% | 5 | 2.087 | 1.201 |
| Outer distance band | 8 | 1.143 | 100.0% | 0 | — | 0.641 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 27.57 | 9.411 | 86.37 | 86.37 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 10.5 and 86.7 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
