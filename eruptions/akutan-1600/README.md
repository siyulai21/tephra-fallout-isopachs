# Akutan, younger caldera eruption (Aleutian Islands, Alaska)

**Eruption age** c. 1.6 cal ka BP · **Mapped fallout** Akutan tephra, including basal ash, scoria, lithic lapilli and fine ash. [Dating reference](https://doi.org/10.1007/s004450050268)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-1600/Single) · **0.5995 km³** · 15 sections, including 11 complete logs and 4 lower bounds. The segmented exponential beyond 2 cm contributes 12.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 8 / 8 | 1.125 | 1.152 |
| Spatial blocks · minimum | 4 / 4 | 1.098 | 1.098 |
| Spatial blocks · range | 3 / 3 | 0.668 | 0.768 |
| Outer quarter · measured | 4 / 4 | 1.045 | 1.130 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-1600/Survey) · Akutan tephra, including basal ash, scoria, lithic lapilli and fine ash

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 15 observations · **0.5047 km³ of bulk fallout** includes 0.4281 km³ inside the 1.68 cm isopach and 0.07652 km³ (15.2%) in the segmented exponential tail. The limited-perimeter screen retains 22 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4947 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.5047 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/akutan-1600-reported.csv) · [Fitting CSV](../../data/inputs/akutan-1600-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-1600) · [Field provenance](../../data/audits/akutan-1600/provenance.json) · [Field audit and sensitivity](../../data/audits/akutan-1600/README.md)

[Phase observations](../../data/inputs/akutan-1600-phases.csv) · [15 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 4 partial

The 0.5 cm loop reaches 119 km SSW. The eastern flank described by Waythomas falls largely in a 168° gap that supplies 38% of volume. The 64 cm loop reaches both southwest stacks, but the map gives only 105 cm at Flat Bight (≥150) and 1.89 cm at 23MKJFL566 (≥10, uncertain contact). Omitting the Long Valley sampling minimum lowers volume from 0.505 to 0.323 km³. Wide held-out intervals cover eight measured beds. No outer distance test was feasible. Power-law continuation gives 1.41 km³. **Limited contour support (limited-perimeter).**

![Akutan, younger caldera eruption (Aleutian Islands, Alaska) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 15 of 15 accepted records. The largest gap between station bearings spans 168.3° clockwise from 33.1°. It accounts for **0.191 km³ (37.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 154 cm at the vent. The nearest accepted site is 4.4 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 1.439 | 100.0% | 4 | 2.768 | 0.985 |
| Quadrants | 0 | — | — | 1 | 1.359 | — |
| Outer distance band | No eligible split | — | — | — | — | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.8604 | 0.508 | 1.409 | 0.4776 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.364 and 3.02 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
