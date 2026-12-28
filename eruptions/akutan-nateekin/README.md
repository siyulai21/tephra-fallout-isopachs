# Akutan, Nateekin tephra (Aleutian Islands, Alaska)

**Eruption age** c. 8,700 years ago · **Mapped fallout** Nateekin and correlated Reef Bight fall from basal ash through coarse beds and upper fines. [Dating reference](https://doi.org/10.14509/32059)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-nateekin/Single) · **1.782 km³** · 35 sections, including 25 complete logs and 10 lower bounds. The segmented exponential beyond 11.3 cm contributes 51.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 17 / 17 | 0.891 | 0.974 |
| Spatial blocks · minimum | 10 / 10 | 0.126 | 0.126 |
| Spatial blocks · range | 6 / 6 | 0.190 | 0.194 |
| Spatial blocks · upper | 2 / 2 | 0.051 | 0.029 |
| Outer quarter · measured | 3 / 3 | 0.659 | 0.653 |
| Outer quarter · minimum | 2 / 2 | 0.000 | 0.000 |
| Outer quarter · range | 2 / 2 | 0.030 | 0.102 |
| Outer quarter · upper | 2 / 2 | 0.072 | 0.032 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-nateekin/Survey) · Nateekin and correlated Reef Bight fall from basal ash through coarse beds and upper fines

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 35 observations · **1.477 km³ of bulk fallout** includes 0.6509 km³ inside the 9.51 cm isopach and 0.8257 km³ (55.9%) in the segmented exponential tail. The limited-perimeter screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 1.229 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.477 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/akutan-nateekin-reported.csv) · [Fitting CSV](../../data/inputs/akutan-nateekin-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-nateekin) · [Field provenance](../../data/audits/akutan-nateekin/provenance.json) · [Field audit and sensitivity](../../data/audits/akutan-nateekin/README.md)

[Phase observations](../../data/inputs/akutan-nateekin-phases.csv) · [35 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 25 complete, 10 partial

Reef Bight and the Akutan Bay sections support a thick inner fall, but the 32 cm loop misses both measured beds that thick. The median gives 11.7 cm at the 46 cm graded section on Unalaska. The 4 and 8 cm lines reach southwest beyond the cluster, across unsampled water and land. Their smooth closure and the northern margin are weakly constrained. The intermediate and proximal panels show the same nested contours and closely spaced markers. Four provisional scoria ties on Akutan affect the volume. Without any Akutan sections, the segmented estimate loses support. The unstable power-law tail gives a total of 67.89 km³ for the selected six ranks and 46.26 km³ for the five ranks bracketed by sites. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

![Akutan, Nateekin tephra (Aleutian Islands, Alaska) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 35 of 35 accepted records. The largest gap between station bearings spans 163.5° clockwise from 268.6°. It accounts for **0.197 km³ (13.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 82.7 cm at the vent. The nearest accepted site is 7.28 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.326 | 90.0% | 10 | 0.603 | 0.826 |
| Quadrants | 17 | 1.472 | 100.0% | 10 | 1.164 | 0.898 |
| Outer distance band | 3 | 0.969 | 100.0% | 2 | 0.346 | 0.615 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.697 | 1.239 | 67.89 | 1.198 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.819 and 5.42 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
