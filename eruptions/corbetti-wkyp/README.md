# Corbetti (Ethiopia)

**Eruption age** 1.2–1.6 ka BP · **Mapped fallout** Wendo Koshe Younger Pumice and its distal ash. [Dating reference](https://doi.org/10.1016/j.quascirev.2025.109685)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 44 observations · **8.32 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/corbetti-wkyp-reported.csv) · [Fitting CSV](../../data/inputs/corbetti-wkyp-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b07c29e283b5d4141260e5f30dfc4a0275aea4cb/eruptions/corbetti-wkyp/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/corbetti-wkyp/provenance.json) · [Field audit and sensitivity](../../data/audits/corbetti-wkyp/README.md)

[Phase observations](../../data/inputs/corbetti-wkyp-phases.csv) · [44 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 31 complete, 13 partial

The 2 cm outer curve reaches 214 km from the vent. The model places 66.6% of its median volume beyond the farthest accepted station.

![Corbetti (Ethiopia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 41 of 44 accepted records. The largest gap between station bearings spans 98.6° clockwise from 244.7°. It accounts for **0.517 km³ (6.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 493 cm at the vent. The nearest accepted site is 2.11 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 1.852 | 97.5% | 8 | 0.390 | 1.008 |
| Quadrants | 34 | 3.217 | 75.0% | 8 | 0.389 | 1.875 |
| Outer distance band | 9 | 3.442 | 77.8% | 0 | — | 2.096 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 8.32 | 3.604 | 15.95 | 15.95 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 7.31 and 9.72 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
