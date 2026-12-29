# Atitlán, W tephra, Guatemala

**Eruption age** 160 ± 9 ka · **Mapped fallout** W primary airfall from basal scoria through mixed and silicic pumice, including distal ash. [Dating reference](https://doi.org/10.1029/2024GC011953)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#atitlan-w/Single) · **240.4 km³** · 25 sections, including 24 complete logs and 1 lower bound. The segmented exponential beyond 5.66 cm contributes 49.4%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 24 / 24 | 0.850 | 2.051 |
| Spatial blocks · minimum | 1 / 1 | 0.376 | 0.534 |
| Outer quarter · measured | 7 / 7 | 1.820 | 4.279 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

W primary airfall from basal scoria through mixed and silicic pumice, including distal ash

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 25 observations · **232.2 km³ of bulk fallout** includes 115.2 km³ inside the 5.66 cm isopach and 117 km³ (50.4%) in the segmented exponential tail. The extended-perimeter screen retains 27 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 217.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 232.2 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/atitlan-w-reported.csv) · [Fitting CSV](../../data/inputs/atitlan-w-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#atitlan-w) · [Field provenance](../../data/audits/atitlan-w/provenance.json) · [Field audit and sensitivity](../../data/audits/atitlan-w/README.md)

[Phase observations](../../data/inputs/atitlan-w-phases.csv) · [25 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 24 complete, 1 partial

The eight closed contours extend north across a gap of nearly 900 km between field sites and the western Gulf cores in that sector. The 4 cm line misses the 5 cm northern core and the 4 cm Pacific bed. The 512 cm line misses three thick readings and encloses three thinner ones. The survey extrapolates across 135° to the southwest and west. The four Gulf correlations strongly affect volume. Removing them reduces the primary whole-section estimate from 240 to 42 km³. **Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation.**

The 4 cm outer contour encloses 23 of 25 accepted records. The largest gap between station bearings spans 134.6° clockwise from 167.6°. It accounts for **35.7 km³ (15.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 997 cm at the vent. The nearest accepted site is 9.35 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.471 | 95.8% | 1 | 1.943 | 1.014 |
| Quadrants | 24 | 1.896 | 100.0% | 1 | 1.819 | 1.769 |
| Outer distance band | 7 | 2.222 | 100.0% | 0 | — | 1.931 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 410.9 | 219.6 | 1487 | 431.1 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 176 and 1.17e+03 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
