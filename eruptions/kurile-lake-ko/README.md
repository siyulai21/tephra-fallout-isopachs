# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Kurile Lake airfall · 57 sites including eight on Paramushir. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 57 observations · **46.04 km³ of bulk fallout** includes 20.35 km³ inside the 4.76 cm isopach and 25.68 km³ (55.8%) in the segmented exponential tail. The quarter-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 41.82 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 46.04 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/kurile-lake-ko-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kurile-lake-ko/paramushir-provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [75 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 68 complete, 7 partial

The nested plume opens north along Kamchatka and broadens to the northwest offshore. Only 49 of 57 positions lie inside the 0.5 cm line. The Sea of Okhotsk flank and offshore closure rely strongly on extrapolation. At 1 cm the segmented contour misses 24 of 42 measured beds at least that thick, up from four on the native grid. All 20 additional misses lie across the Sea of Okhotsk. **More than half of the estimate depends on extrapolation. The 0.5 cm line encloses only 49/57 records.**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 49 of 57 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.25 km³ (11.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 180 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 48 | 2.276 | 83.4% | 5 | 1.219 | 1.533 |
| Quadrants | 48 | 2.160 | 93.8% | 5 | 1.457 | 2.327 |
| Outer distance band | 13 | 1.714 | 69.2% | 0 | — | 1.026 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 96 | 42.27 | 1517 | 45.04 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 45.8 and 235 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
