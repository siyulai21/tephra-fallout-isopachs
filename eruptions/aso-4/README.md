# Aso-4 caldera-forming eruption

**Eruption age** 86.4 ± 1.1 ka · **Mapped fallout** Aso-4 fallout including Kairei and Mirai cores, Yamato Bank and the Nojiri host limit · 131 sites. [Dating reference](https://doi.org/10.1016/j.jquageo.2019.01.005)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4/Single) · **693.1 km³** · 128 sections, including 122 complete logs and 6 lower bounds. The segmented exponential beyond 2.38 cm contributes 54.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

3 sections supply no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 93 / 93 | 1.057 | 1.017 |
| Spatial blocks · minimum | 6 / 6 | 0.980 | 0.980 |
| Spatial blocks · range | 18 / 18 | 0.535 | 0.535 |
| Spatial blocks · upper | 11 / 11 | 0.003 | 0.003 |
| Outer quarter · measured | 26 / 26 | 0.919 | 0.919 |
| Outer quarter · minimum | 1 / 1 | 1.185 | 1.185 |
| Outer quarter · range | 5 / 5 | 0.884 | 0.891 |
| Outer quarter · upper | 1 / 1 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Aso-4 fallout including Kairei and Mirai cores, Yamato Bank and the Nojiri host limit · 131 sites

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 131 observations · **609.2 km³ of bulk fallout** includes 300.3 km³ inside the 2.38 cm isopach and 308.9 km³ (50.7%) in the segmented exponential tail. The quarter-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 570.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 609.2 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/aso-4-umagaeshi-reported.csv) · [Fitting CSV](../../data/inputs/aso-4-umagaeshi-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4) · [Field provenance](../../data/audits/Aso-4/occurrence-review/umagaeshi-provenance.json) · [Field audit and sensitivity](../../data/audits/Aso-4/occurrence-review/README.md)

[Phase observations](../../data/inputs/aso-4-phases.csv) · [131 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 122 complete, 9 partial

The 2 cm survey contour covers 130 of 131 sites. The KR02-15 line adds eastern Pacific support. Whole-section SPS gives 4.26, 3.24 and 3.65 cm at PC-2B, PC-3 and PC-7 against 7, 4 and 10 cm. The northern end of this transect and Mirai PC-1 are underpredicted. Removing the entire Kairei line cuts whole volume by 50.71 km³. **Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation.**

The 2 cm outer contour encloses 130 of 131 accepted records. The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **25.3 km³ (4.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 88.5 cm at the vent. The nearest accepted site is 14.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 93 | 1.569 | 90.7% | 6 | 1.441 | 1.099 |
| Quadrants | 93 | 1.791 | 100.0% | 6 | 0.827 | 1.631 |
| Outer distance band | 26 | 1.805 | 76.9% | 1 | 2.867 | 0.934 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 475 | 598.6 | 1964 | 1964 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 297 and 907 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
