# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Single) · **33.19 km³** · 141 sections, including 131 complete logs and 10 lower bounds. The segmented exponential beyond 2 cm contributes 22.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 70 / 70 | 1.267 | 1.030 |
| Spatial blocks · minimum | 10 / 10 | 0.480 | 0.447 |
| Spatial blocks · range | 46 / 46 | 0.258 | 0.253 |
| Spatial blocks · upper | 15 / 15 | 0.041 | 0.051 |
| Outer quarter · measured | 19 / 19 | 0.392 | 0.401 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 14 / 14 | 0.252 | 0.252 |
| Outer quarter · upper | 1 / 1 | 0.793 | 0.915 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 142 observations · **34.74 km³ of bulk fallout** includes 24.32 km³ inside the 2.38 cm isopach and 10.42 km³ (30.0%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 31.94 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 34.74 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/toya-iwanai-reported.csv) · [Fitting CSV](../../data/inputs/toya-iwanai-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya) · [Field provenance](../../data/audits/toya/iwanai-provenance.json) · [Field audit and sensitivity](../../data/audits/toya/shakotan-hokuto.md)

[Phase observations](../../data/inputs/toya-phases.csv) · [142 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 131 complete, 11 partial

The 4 cm survey contour encloses 138 of 142 sites. Midorigaoka lies near the 16 cm line with 15–30 cm logged. At Iwanai the survey gives about 14.6 cm at two holes less than a kilometre apart. It exceeds one conditional ceiling of 10 cm and misses the ≥70 cm floor at the other. The lobe crossing the Pacific east of Honshu lacks a dense offshore transect.

The 4 cm outer contour encloses 138 of 142 accepted records. The largest gap between station bearings spans 45.9° clockwise from 98.3°. It accounts for **4.82 km³ (13.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 21 cm at the vent. The nearest accepted site is 9.31 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 71 | 1.314 | 97.3% | 9 | 0.523 | 1.111 |
| Quadrants | 71 | 1.482 | 97.4% | 9 | 0.729 | 0.935 |
| Outer distance band | 19 | 0.868 | 100.0% | 1 | 0.055 | 0.421 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 48.33 | 31.84 | 242.6 | 29.46 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 23.5 and 250 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
