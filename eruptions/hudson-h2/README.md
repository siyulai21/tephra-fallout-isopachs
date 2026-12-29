# Hudson, H2 eruption (Chile)

**Eruption age** 4,265 ± 65 cal yr BP · **Mapped fallout** All primary H2 fallout across Patagonia, including undivided local ash and pumice beds. [Dating reference](https://doi.org/10.1016/j.quascirev.2021.107074)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h2/Single) · **11.87 km³** · 18 sections, including 15 complete logs and 3 lower bounds. The segmented exponential beyond 2.38 cm contributes 21.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

The outer contour encloses 16 of 18 sections.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 11 / 11 | 0.899 | 0.839 |
| Spatial blocks · minimum | 3 / 3 | 0.589 | 0.647 |
| Spatial blocks · range | 1 / 1 | 1.539 | 1.540 |
| Spatial blocks · upper | 3 / 3 | 0.000 | 0.000 |
| Outer quarter · measured | 1 / 1 | 1.872 | 2.150 |
| Outer quarter · minimum | 1 / 1 | 1.961 | 1.965 |
| Outer quarter · range | 1 / 1 | 1.774 | 1.762 |
| Outer quarter · upper | 2 / 2 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

All primary H2 fallout across Patagonia, including undivided local ash and pumice beds

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 18 observations · **10.02 km³ of bulk fallout** includes 7.68 km³ inside the 2.38 cm isopach and 2.341 km³ (23.4%) in the segmented exponential tail. The extended-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 9.407 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 10.02 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-h2-reported.csv) · [Fitting CSV](../../data/inputs/hudson-h2-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-h2) · [Field provenance](../../data/audits/hudson-h2/provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-h2/README.md)

[Phase observations](../../data/inputs/hudson-h2-phases.csv) · [18 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 15 complete, 3 partial

Six closed Single contours extend east at 96–97°, from 213 km at 16 cm to 790 km at 0.5 cm. The survey contracts the eastern lobe. Neither the near-vent gradient nor the offshore reach has direct control. Edita lies outside 0.5 cm despite a reported 1 cm. Single gives 0.89 cm at Esponja against 0.2 cm and 7.7 cm at SCH against 11–20 cm. The extrapolated tail supplies 21% of 11.87 km³. Dropping the three eastern outcrops lowers Single to 6.91 km³. Dropping the tentative Esponja bed raises it to 23.99 km³. Correlation, redeposition and sparse distal support limit confidence. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 15/18 records.**

The 0.5 cm outer contour encloses 15 of 18 accepted records. The largest gap between station bearings spans 194.9° clockwise from 167.3°. It accounts for **0.251 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 39 cm at the vent. The nearest accepted site is 51.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.466 | 93.8% | 3 | 1.138 | 0.832 |
| Quadrants | 2 | 2.381 | 100.0% | 1 | 1.202 | 2.129 |
| Outer distance band | 1 | 2.155 | 100.0% | 1 | 2.567 | 1.786 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 14.34 | 9.402 | 27.3 | 9.064 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 6.33 and 52.5 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
