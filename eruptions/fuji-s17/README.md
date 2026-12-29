# Fuji, S-17 eruption (Japan)

**Eruption age** c. 700 cal BCE · **Mapped fallout** Whole S-17 fallout from basal lapilli through interbedded ash and upper scoria, excluding S-17′. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-s17/Single) · **0.1323 km³** · 29 sections, including 26 complete logs and 3 lower bounds. The segmented exponential beyond 8 cm contributes 36.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 17 / 17 | 0.659 | 0.853 |
| Spatial blocks · minimum | 3 / 3 | 1.601 | 1.601 |
| Spatial blocks · range | 8 / 8 | 0.834 | 0.838 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 8 / 8 | 0.375 | 0.756 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Whole S-17 fallout from basal lapilli through interbedded ash and upper scoria, excluding S-17′

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 29 observations · **0.1132 km³ of bulk fallout** includes 0.07005 km³ inside the 8 cm isopach and 0.04315 km³ (38.1%) in the segmented exponential tail. The quarter-perimeter screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 0.1019 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1132 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-s17-reported.csv) · [Fitting CSV](../../data/inputs/fuji-s17-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-s17) · [Field provenance](../../data/audits/fuji-s17/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-s17/README.md)

[Phase observations](../../data/inputs/fuji-s17-phases.csv) · [29 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 26 complete, 3 partial

Eight nested Single contours reach 512 cm at the summit. The survey resolves seven through 256 cm. Single extends east-northeast to 29.0 km at 4 cm and the survey reaches 27.2 km almost due east. Single misses 4 cm at Otome and 13 cm at Yubunehara on the 8 cm line but predicts 17 cm at Suginasawa against 2.5 cm. The 115° western gap carries 8.1% of survey volume. The tail contributes 36% of Single and 38% of the survey. Removing the three summit and crater-wall logs raises Single from 0.132 to 0.193 km³. Possible ballistic material, welding and tentative correlations limit interpretation.

The 4 cm outer contour encloses 27 of 29 accepted records. The largest gap between station bearings spans 115.3° clockwise from 187.9°. It accounts for **0.00922 km³ (8.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 546 cm at the vent. The nearest accepted site is 0.293 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.491 | 95.0% | 3 | 1.684 | 1.148 |
| Quadrants | 17 | 1.240 | 91.7% | 3 | 0.598 | 0.589 |
| Outer distance band | 8 | 0.934 | 100.0% | 0 | — | 0.482 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3931 | 0.1047 | 1.276 | 0.3806 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.155 and 1.31 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
