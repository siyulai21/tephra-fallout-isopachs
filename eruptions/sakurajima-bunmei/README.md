# Sakurajima Bunmei eruption

**Eruption age** 1471–1476 CE · **Mapped fallout** P3 fallout including the seven Futamata falls and Sakamoto-A · 121 sites. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei/Single) · **0.7043 km³** · 122 sections, including 118 complete logs and 4 lower bounds. The segmented exponential beyond 3.36 cm contributes 24.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 106 / 106 | 1.343 | 1.497 |
| Spatial blocks · minimum | 4 / 4 | 0.616 | 0.616 |
| Spatial blocks · range | 9 / 9 | 0.226 | 0.218 |
| Spatial blocks · upper | 3 / 3 | 0.058 | 0.016 |
| Outer quarter · measured | 24 / 24 | 0.609 | 0.527 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 3 / 3 | 0.171 | 0.142 |
| Outer quarter · upper | 3 / 3 | 0.047 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P3 fallout including the seven Futamata falls and Sakamoto-A · 121 sites

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 121 observations · **0.7153 km³ of bulk fallout** includes 0.5257 km³ inside the 3.36 cm isopach and 0.1896 km³ (26.5%) in the segmented exponential tail. The extended-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.687 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.7153 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-bunmei-futamata-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-bunmei-futamata-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei) · [Field provenance](../../data/audits/Sakurajima-historical/futamata-provenance.json) · [Field audit and sensitivity](../../data/audits/Sakurajima-historical/futamata.md)

[Phase observations](../../data/inputs/sakurajima-bunmei-phases.csv) · [122 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 118 complete, 4 partial

The 4 cm contour encloses 115 of 121 sites. The Sakamoto-A excavation is near Kajiya B but records an independent range of 10–15 cm. Whole-section SPS gives 7.70 cm. The range assumes the undisturbed eastern patch lies within the site range. No local pulse is separately supported. **Limited contour support (extended-perimeter).**

The 4 cm outer contour encloses 115 of 121 accepted records. The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0476 km³ (6.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 858 cm at the vent. The nearest accepted site is 2.41 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 106 | 1.748 | 86.3% | 3 | 1.186 | 1.284 |
| Quadrants | 106 | 1.966 | 88.5% | 3 | 0.620 | 1.493 |
| Outer distance band | 25 | 1.219 | 100.0% | 0 | — | 0.609 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.542 | 0.69 | 3.174 | 0.9012 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.668 and 4.62 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
