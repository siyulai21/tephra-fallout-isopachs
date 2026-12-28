# Fuji, Futatsuzuka eruption (Japan)

**Eruption age** c. 70 cal BCE · **Mapped fallout** Futatsuzuka scoria and ash fall, both Tarōbō packages and undivided flank beds. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-futatsuzuka/Single) · **0.08799 km³** · 12 sections, including 11 complete logs and 1 lower bound. The segmented exponential beyond 11.3 cm contributes 52.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 9 / 11 | 0.453 | 0.438 |
| Spatial blocks · minimum | 0 / 1 | — | — |
| Outer quarter · measured | 3 / 3 | 0.752 | 0.578 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-futatsuzuka/Survey) · Futatsuzuka scoria and ash fall, both Tarōbō packages and undivided flank beds

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 12 observations · **0.1067 km³ of bulk fallout** includes 0.03537 km³ inside the 13.5 cm isopach and 0.07133 km³ (66.8%) in the segmented exponential tail. The limited-perimeter screen retains 8 ranks. The outermost 8 set the initial slope. A single exponential fitted over one doubling gives 0.09468 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1067 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-futatsuzuka-reported.csv) · [Fitting CSV](../../data/inputs/fuji-futatsuzuka-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-futatsuzuka) · [Field provenance](../../data/audits/fuji-futatsuzuka/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-futatsuzuka/README.md)

[Phase observations](../../data/inputs/fuji-futatsuzuka-phases.csv) · [12 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 1 partial

All three contours form nested loops toward the east-southeast. The proximal 32 cm line encloses GS-FJ-23 (8 cm), while the median at Tarōbō is 64 cm against 167 cm measured. At intermediate scale the 16 cm line extends beyond the tentative 12 cm ash at Dainichidō. At full extent it misses both the 21 and 24 cm beds. The 8 cm line encloses even the 4 cm Yōsawa bed. A 282° gap in station bearings and 67% extrapolation limit the volume estimate. **Sparse training data required radial predictions in 2 held-out folds. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

![Fuji, Futatsuzuka eruption (Japan) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 12 of 12 accepted records. The largest gap between station bearings spans 282.4° clockwise from 149.7°. It accounts for **0.0233 km³ (21.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 124 cm at the vent. The nearest accepted site is 1.77 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.221 | 100.0% | 1 | 1.642 | 0.713 |
| Quadrants | 11 | 1.645 | 100.0% | 1 | 1.347 | 1.018 |
| Outer distance band | 3 | 1.170 | 100.0% | 0 | — | 0.660 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.1013 | 0.09272 | 193.3 | 0.3601 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.052 and 0.243 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
