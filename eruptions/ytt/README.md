# Youngest Toba Tuff eruption (YTT)

**Eruption age** 73.88 ± 0.32 ka · **Mapped fallout** Primary YTT airfall including two Unit 2 ash beds with revised SO189/2 and Lake Chala positions. [Dating reference](https://doi.org/10.1073/pnas.1208178109)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#ytt/Single) · **1496 km³** · 99 sections, including 74 complete logs and 25 lower bounds. The segmented exponential beyond 0.5 cm contributes 7.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

19 sections supply no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 66 / 66 | 1.537 | 1.716 |
| Spatial blocks · minimum | 25 / 25 | 0.667 | 0.709 |
| Spatial blocks · range | 8 / 8 | 1.649 | 1.761 |
| Outer quarter · measured | 5 / 5 | 1.438 | 1.464 |
| Outer quarter · minimum | 10 / 10 | 0.262 | 0.264 |
| Outer quarter · range | 2 / 2 | 2.257 | 2.200 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Primary YTT airfall including two Unit 2 ash beds with revised SO189/2 and Lake Chala positions

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 111 observations · **1316 km³ of bulk fallout** includes 1219 km³ inside the 0.5 cm isopach and 97 km³ (7.4%) in the segmented exponential tail. The extended-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1301 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1316 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/ytt-sonne-reported.csv) · [Fitting CSV](../../data/inputs/ytt-sonne-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#ytt) · [Field provenance](../../data/audits/YTT/chala-provenance.json) · [Field audit and sensitivity](../../data/audits/YTT/chala.md)

[Phase observations](../../data/inputs/ytt-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 74 complete, 44 partial

The 0.5 cm contour encloses 103 of 111 survey sites. The broad oval extends northwest of Sumatra and beyond the ocean core network. The East African glass bed lies outside that line and constrains the thin tail. The new drill fix has little effect compared with removing the isolated observation. **Limited contour support (extended-perimeter).**

The 0.5 cm outer contour encloses 103 of 111 accepted records. The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **139 km³ (10.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 33 cm at the vent. The nearest accepted site is 36.3 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.754 | 93.1% | 5 | 1.170 | 1.362 |
| Quadrants | 69 | 2.244 | 95.7% | 5 | 1.348 | 2.342 |
| Outer distance band | 7 | 1.741 | 85.7% | 0 | — | 1.180 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1385 | 1302 | 1567 | 1271 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 854 and 2.44e+03 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
