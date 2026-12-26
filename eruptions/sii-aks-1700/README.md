# Sii Aks (Tseax, Canada)

**Eruption age** c. 1700 CE · **Mapped fallout** Satellite and main-cone primary tephra fall. [Dating reference](https://doi.org/10.1007/s00445-026-01941-5)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 118 observations · **0.002802 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/sii-aks-1700-reported.csv) · [Fitting CSV](../../data/inputs/sii-aks-1700-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/bf17a2612fb86ca97bd216467b97aa5837ef44ea/eruptions/sii-aks-1700/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/sii-aks-1700/provenance.json) · [Field audit and sensitivity](../../data/audits/sii-aks-1700/README.md)

[Phase observations](../../data/inputs/sii-aks-1700-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 93 complete, 25 partial

The 1 cm outer curve reaches 3.7 km from the vent. The model places 32.9% of its median volume beyond the farthest accepted station.

![Sii Aks (Tseax, Canada) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 118 of 118 accepted records. The largest gap between station bearings spans 26.7° clockwise from 206.8°. It accounts for **4.86e-05 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 120 cm at the vent. The nearest accepted site is 0.215 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.663 | 94.0% | 25 | 1.179 | 0.919 |
| Quadrants | 89 | 1.687 | 98.6% | 25 | 1.227 | 1.062 |
| Outer distance band | 27 | 2.025 | 100.0% | 1 | 0.830 | 1.652 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.002802 | 0.001855 | 0.002358 | 0.001819 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.00252 and 0.003 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
