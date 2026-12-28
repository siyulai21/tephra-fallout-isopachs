# Lower Pumice 2 (Santorini, Greece)

**Eruption age** 176.7 ± 0.6 ka · **Mapped fallout** LP2-A precursor and Plinian falls, with marine V-1 ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2/Single) · **2.128 km³** · 19 sections, including 18 complete logs and 1 lower bound. The segmented exponential beyond 40.7 cm contributes 43.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 18 / 18 | 1.537 | 1.571 |
| Spatial blocks · minimum | 1 / 1 | 1.171 | 1.171 |
| Outer quarter · measured | 5 / 5 | 4.102 | 4.027 |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2/Survey) · LP2-A precursor and Plinian falls, with marine V-1 ash

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 19 observations · **1.991 km³ of bulk fallout** includes 1.129 km³ inside the 38.1 cm isopach and 0.8627 km³ (43.3%) in the segmented exponential tail. The extended-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.951 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.991 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/lower-pumice-2-reported.csv) · [Fitting CSV](../../data/inputs/lower-pumice-2-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2) · [Field provenance](../../data/audits/lower-pumice-2/provenance.json) · [Field audit and sensitivity](../../data/audits/lower-pumice-2/README.md)

[Phase observations](../../data/inputs/lower-pumice-2-phases.csv) · [19 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 18 complete, 1 partial

The 16 cm outline encloses all 18 Thera sections and reaches 57 km east. The eastward trend agrees with fieldwork, but the map is too thin. It gives 10.6 m at D03 near Cape Katothera (25.8 m measured), about 38–49 cm on Anafi at 31–38 km (120–150 cm reported regionally) and 0.026 cm at KL51 (6 cm). The two thickest sites exceed both geographic and quadrant 95% intervals. About 76% of the mapped volume is outside the station hull. Removing KL51 lowers bulk volume from 1.99 to 1.17 km³. Treat the reconstructed reach and volume as poorly constrained. **Limited contour support (extended-perimeter).**

![Lower Pumice 2 (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 16 cm outer contour encloses 18 of 19 accepted records. The largest gap between station bearings spans 140.8° clockwise from 206.3°. It accounts for **0.0442 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 4.31e+03 cm at the vent. The nearest accepted site is 2.91 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 1.781 | 87.5% | 1 | 3.590 | 1.194 |
| Quadrants | 18 | 2.143 | 75.0% | 1 | 3.725 | 1.201 |
| Outer distance band | 5 | 1.904 | 100.0% | 0 | — | 1.833 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 19.42 | 2.111 | 42.61 | 42.53 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 6.56 and 93.7 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
