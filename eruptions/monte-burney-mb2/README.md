# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** MB2 fallout · 33 sites including Lake Stewart and two 2004 fjord cores. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 33 observations · **17.73 km³ of bulk fallout** includes 4.225 km³ inside the 2.38 cm isopach and 13.51 km³ (76.2%) in the segmented exponential tail. The sparse-brackets screen retains 7 ranks. The outermost 7 set the initial slope. A single exponential fitted over one doubling gives 13.84 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 17.73 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/monte-burney-mb2-stewart-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-stewart-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#monte-burney-mb2) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/stewart-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/README.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [33 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 32 complete, 1 partial

The 2 cm contour encloses all 33 records. The southern reach extends well beyond the field data. STU1 plots inside the 4 cm loop at the lake proxy with 4.75 cm mapped against about 1.5 cm observed. STU3 is corroboration only. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 33 of 33 accepted records. The largest gap between station bearings spans 263.9° clockwise from 199.6°. It accounts for **2.07 km³ (11.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 9.67 cm at the vent. The nearest accepted site is 40.4 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 29 | 1.014 | 100.0% | 1 | 1.313 | 0.539 |
| Quadrants | 29 | 1.609 | 100.0% | 1 | 0.417 | 0.909 |
| Outer distance band | 9 | 0.911 | 100.0% | 0 | — | 0.463 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 10.24 | 13.94 | 1665 | 11.46 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 5.29 and 26.4 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
