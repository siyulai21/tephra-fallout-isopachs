# Fuji, Aramaki eruption (Japan)

**Eruption age** c. 400 cal BCE · **Mapped fallout** Aramaki scoria fall from basal lapilli through upper bomb-rich beds and undivided flank deposits. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-aramaki/Single) · **0.01443 km³** · 17 sections, including 16 complete logs and 1 lower bound. The segmented exponential beyond 19 cm contributes 46.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 14 / 14 | 0.776 | 0.811 |
| Spatial blocks · minimum | 1 / 1 | 0.532 | 0.532 |
| Spatial blocks · range | 1 / 1 | 0.522 | 0.522 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 5 / 5 | 1.342 | 1.512 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-aramaki/Survey) · Aramaki scoria fall from basal lapilli through upper bomb-rich beds and undivided flank deposits

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **0.01474 km³ of bulk fallout** includes 0.007716 km³ inside the 19 cm isopach and 0.007023 km³ (47.6%) in the segmented exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.01299 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.01474 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-aramaki-reported.csv) · [Fitting CSV](../../data/inputs/fuji-aramaki-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-aramaki) · [Field provenance](../../data/audits/fuji-aramaki/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-aramaki/README.md)

[Phase observations](../../data/inputs/fuji-aramaki-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 1 partial

The six nested loops extend east with no flagged bends. At the summit the 128 cm line misses two measured stations. Bombs contribute to proximal thickness. At intermediate scale the 32 cm line encloses the 18 cm Hōei wall bed. At full extent 4 cm encloses all sites but the mapped median at Dainichidō is only 4.2 cm against 18 cm. With the outer band withheld the median there falls to 0.76 cm. Wide predictive intervals, a 144° western gap and a 48% extrapolated tail limit the volume estimate. **Sparse training data required radial predictions in 1 held-out fold.**

![Fuji, Aramaki eruption (Japan) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 17 of 17 accepted records. The largest gap between station bearings spans 143.5° clockwise from 170.8°. It accounts for **0.000223 km³ (1.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 216 cm at the vent. The nearest accepted site is 0.308 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 14 | 1.246 | 100.0% | 1 | 1.217 | 0.690 |
| Quadrants | 14 | 1.448 | 100.0% | 1 | 0.996 | 0.671 |
| Outer distance band | 5 | 1.807 | 100.0% | 0 | — | 1.382 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.02483 | 0.0129 | 28.88 | 0.01221 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.00977 and 0.146 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
