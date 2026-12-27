# Cape Thera (Santorini, Greece)

**Eruption age** 156.9 ± 2.3 ka · **Mapped fallout** Opening ash and CTR-A pumice fall, with undifferentiated marine ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 29 observations · **0.9691 km³ of bulk fallout** includes 0.6119 km³ inside the 4 cm isopach and 0.3571 km³ (36.9%) in the segmented exponential tail. The extended-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.9479 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.9691 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cape-thera-reported.csv) · [Fitting CSV](../../data/inputs/cape-thera-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-thera) · [Field provenance](../../data/audits/cape-thera/provenance.json) · [Field audit and sensitivity](../../data/audits/cape-thera/README.md)

[Phase observations](../../data/inputs/cape-thera-phases.csv) · [29 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 5 complete, 24 partial

The 2 cm contour encloses 27 of 29 records. The intermediate view follows the east-southeast extension past the inner Phira cluster. The line closes about 119 km from the vent. A tentative 42 cm LC21 correlation and sparse marine control make this closure uncertain. Inspect the 123° gap to the west and compare the land-only fit in the audit. **Limited contour support (extended-perimeter).**

![Cape Thera (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 27 of 29 accepted records. The largest gap between station bearings spans 122.8° clockwise from 210.3°. It accounts for **0.0327 km³ (3.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 300 cm at the vent. The nearest accepted site is 2.39 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 4 | 1.903 | 83.3% | 24 | 0.775 | 1.163 |
| Quadrants | 4 | 2.375 | 83.3% | 24 | 1.017 | 1.917 |
| Outer distance band | 4 | 2.780 | 75.0% | 3 | 1.073 | 3.189 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-thera/Joint) | 0.1786 | 28.3% |
| [CTR-A](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-thera/CTR-A) | 0.1786 | 28.3% |

No separate excess map is supported. A subtotal can omit fallout. CTR-A alone has spatial support. Five positive differences cannot map the other opening beds or the undifferentiated marine ash. The subtotal severely underpredicts measured sections.

The soft volume range is 0.4845–1.938 km³, based on the published single field (0.9691 km³). It applies once to the sum.

**Extrapolation warning.** The sum is 0.18 times the reference and falls outside this range.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 4 / 4 | 6.128 | 1.326 |
| Outer quarter | 4 / 4 | 5.748 | 3.188 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 5.517 | 1.009 | 14.49 | 0.9296 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.97 and 19 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
