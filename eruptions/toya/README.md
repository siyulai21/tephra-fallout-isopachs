# Tōya caldera-forming eruption

**Eruption age** 109 ± 3 ka · **Mapped fallout** Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections. [Dating reference](https://www.gsj.jp/Map/JP/lvi.html#lvi05)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#toya/Single) · **35.46 km³** · 126 sections, including 117 complete logs and 9 lower bounds. The segmented exponential beyond 2 cm contributes 22.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 63 / 63 | 1.269 | 1.161 |
| Spatial blocks · minimum | 9 / 9 | 0.135 | 0.132 |
| Spatial blocks · range | 45 / 45 | 0.280 | 0.278 |
| Spatial blocks · upper | 9 / 9 | 0.056 | 0.067 |
| Outer quarter · measured | 18 / 18 | 0.419 | 0.424 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 11 / 11 | 0.325 | 0.325 |
| Outer quarter · upper | 1 / 1 | 0.669 | 0.734 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Widespread Tōya ash and basal Unit 1 fallout, including Ōnodai and Ichinohe sections

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 127 observations · **38.93 km³ of bulk fallout** includes 25.95 km³ inside the 2.38 cm isopach and 12.98 km³ (33.3%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 35.44 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 38.93 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/toya-iwanai-reported.csv) · [Fitting CSV](../../data/inputs/toya-iwanai-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#toya) · [Field provenance](../../data/audits/toya/iwanai-provenance.json) · [Field audit and sensitivity](../../data/audits/toya/ottomo.md)

[Phase observations](../../data/inputs/toya-phases.csv) · [127 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 117 complete, 10 partial

The 4 cm outline encloses 123 of 127 survey sites. The southern lobe gives 12 cm at Ottomo against 4–7 cm on the scaled log. On the northern flank the map gives 2.4 cm at Mizuho against 1 cm if the correlation holds. Approximate positions, the disputed identification and sparse offshore coverage limit interpretation.

The 4 cm outer contour encloses 123 of 127 accepted records. The largest gap between station bearings spans 45.9° clockwise from 98.3°. It accounts for **5.86 km³ (15.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 23.3 cm at the vent. The nearest accepted site is 9.31 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 64 | 1.391 | 96.7% | 8 | 0.420 | 1.324 |
| Quadrants | 64 | 1.508 | 96.9% | 8 | 0.509 | 0.928 |
| Outer distance band | 18 | 0.883 | 100.0% | 1 | 0.061 | 0.455 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 54.74 | 35.31 | 278.9 | 32.88 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 26 and 257 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
