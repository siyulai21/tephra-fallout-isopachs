# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Single) · **35.94 km³** · 125 sections, including 116 complete logs and 9 lower bounds. The segmented exponential beyond 2 cm contributes 22.8%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 62 / 62 | 1.193 | 1.097 |
| Spatial blocks · minimum | 9 / 9 | 0.137 | 0.133 |
| Spatial blocks · range | 44 / 44 | 0.267 | 0.266 |
| Spatial blocks · upper | 10 / 10 | 0.055 | 0.064 |
| Outer quarter · measured | 17 / 17 | 0.388 | 0.391 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 11 / 11 | 0.318 | 0.318 |
| Outer quarter · upper | 2 / 2 | 0.291 | 0.333 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 126 observations · **39.91 km³ of bulk fallout** includes 26.52 km³ inside the 2.38 cm isopach and 13.38 km³ (33.5%) in the segmented exponential tail. The extended-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 36.31 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 39.91 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/toya-iwanai-reported.csv) · [Fitting CSV](../../data/inputs/toya-iwanai-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya) · [Field provenance](../../data/audits/toya/iwanai-provenance.json) · [Field audit and sensitivity](../../data/audits/toya/iwanai.md)

[Phase observations](../../data/inputs/toya-phases.csv) · [126 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 116 complete, 10 partial

The 4 cm contour encloses 122 of 126 sites. The southern lobe gives 8.8 cm at Kakumazaki against 10 cm in the mud. The map gives only 18.4 cm at Iwanai B against at least about 70 cm of identified ash. Weathering and offshore gaps limit the western flank. **Limited contour support (extended-perimeter).**

The 4 cm outer contour encloses 122 of 126 accepted records. The largest gap between station bearings spans 45.9° clockwise from 98.3°. It accounts for **5.97 km³ (15.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 23 cm at the vent. The nearest accepted site is 9.31 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 63 | 1.377 | 96.6% | 8 | 0.411 | 1.296 |
| Quadrants | 63 | 1.498 | 96.7% | 8 | 0.500 | 0.919 |
| Outer distance band | 17 | 0.825 | 100.0% | 1 | 0.056 | 0.404 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 57.34 | 36.17 | 294.8 | 33.61 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 26.2 and 302 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
