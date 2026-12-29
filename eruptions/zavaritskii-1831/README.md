# Zavaritskii caldera (Simushir, Kuril Islands, Russia)

**Eruption age** Summer 1831 CE · **Mapped fallout** Zav-1 (ZV-40) primary fallout, including fine ash, pumice and scoria. [Dating reference](https://doi.org/10.1073/pnas.2416699122)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#zavaritskii-1831/Single) · **5.136 km³** · 36 sections, including 31 complete logs and 5 lower bounds. The segmented exponential beyond 9.51 cm contributes 32.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 31 / 31 | 1.546 | 2.370 |
| Spatial blocks · minimum | 5 / 5 | 3.815 | 6.774 |
| Outer quarter · measured | 6 / 6 | 5.149 | 8.275 |
| Outer quarter · minimum | 3 / 3 | 5.674 | 9.455 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Zav-1 (ZV-40) primary fallout, including fine ash, pumice and scoria

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 36 observations · **4.294 km³ of bulk fallout** includes 2.628 km³ inside the 6.73 cm isopach and 1.666 km³ (38.8%) in the segmented exponential tail. The extended-perimeter screen retains 22 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 4.161 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 4.294 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/zavaritskii-1831-reported.csv) · [Fitting CSV](../../data/inputs/zavaritskii-1831-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#zavaritskii-1831) · [Field provenance](../../data/audits/zavaritskii-1831/provenance.json) · [Field audit and sensitivity](../../data/audits/zavaritskii-1831/README.md)

[Phase observations](../../data/inputs/zavaritskii-1831-phases.csv) · [36 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 31 complete, 5 partial

The 2 cm survey outline encloses 33 of 36 sites. It opens broadly west of the rim, extends southwest along the islands and contracts abruptly to the northeast. The 9.7 cm survey median at House 31 falls just below the stated minimum. The whole-section fit gives 14.5 cm there but still falls below both Urup minima. Cross-axis ocean coverage remains poor. **Limited contour support (extended-perimeter).**

The 2 cm outer contour encloses 33 of 36 accepted records. The largest gap between station bearings spans 139.1° clockwise from 59.5°. It accounts for **0.407 km³ (9.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.02e+03 cm at the vent. The nearest accepted site is 1.62 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 31 | 1.831 | 83.3% | 5 | 1.626 | 1.985 |
| Quadrants | 31 | 2.400 | 83.3% | 5 | 2.257 | 3.273 |
| Outer distance band | 6 | 2.922 | 66.7% | 3 | 3.141 | 3.179 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 18.21 | 4.418 | 107.3 | 3.893 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 6.48 and 59.1 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
