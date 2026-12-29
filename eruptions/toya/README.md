# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Single) · **33.55 km³** · 134 sections, including 125 complete logs and 9 lower bounds. The segmented exponential beyond 2 cm contributes 23.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 66 / 66 | 1.328 | 1.054 |
| Spatial blocks · minimum | 9 / 9 | 0.164 | 0.141 |
| Spatial blocks · range | 45 / 45 | 0.272 | 0.262 |
| Spatial blocks · upper | 14 / 14 | 0.080 | 0.084 |
| Outer quarter · measured | 19 / 19 | 0.402 | 0.406 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 12 / 12 | 0.265 | 0.265 |
| Outer quarter · upper | 1 / 1 | 1.244 | 1.283 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 135 observations · **34.63 km³ of bulk fallout** includes 24.72 km³ inside the 2 cm isopach and 9.908 km³ (28.6%) in the segmented exponential tail. The quarter-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 32.09 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 34.63 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/toya-iwanai-reported.csv) · [Fitting CSV](../../data/inputs/toya-iwanai-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya) · [Field provenance](../../data/audits/toya/iwanai-provenance.json) · [Field audit and sensitivity](../../data/audits/toya/shakotan-hokuto.md)

[Phase observations](../../data/inputs/toya-phases.csv) · [135 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 125 complete, 10 partial

The 4 cm contour encloses 131 of 135 survey locations. Both fields elongate roughly north–south with a northeast tilt and a southern extension. The clustered western bores constrain one small area. At M-3 the survey predicts 10.7 cm and the section fit 12.1 cm against a 5 cm ceiling. See the Kamoenai group omission and Hokuto position tests.

The 4 cm outer contour encloses 131 of 135 accepted records. The largest gap between station bearings spans 45.9° clockwise from 98.3°. It accounts for **4.88 km³ (14.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 19.9 cm at the vent. The nearest accepted site is 9.31 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 67 | 1.373 | 97.0% | 8 | 0.345 | 1.341 |
| Quadrants | 67 | 1.525 | 97.9% | 8 | 0.530 | 0.979 |
| Outer distance band | 19 | 0.898 | 100.0% | 1 | 0.048 | 0.437 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 47.36 | 32.41 | 286.4 | 29.6 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 23.1 and 236 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
