# Al Madinah (Saudi Arabia)

**Eruption age** 1256 CE · **Mapped fallout** Composite scoria lapilli and ash fall from the Harrat Rahat fissure. [Dating reference](https://doi.org/10.1007/s00445-014-0890-y)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 124 observations · **0.02462 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/al-madinah-1256-reported.csv) · [Fitting CSV](../../data/inputs/al-madinah-1256-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/24f7d19c09258a77cb5ee225395da5cc4bc0d52f/eruptions/al-madinah-1256/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/al-madinah-1256/provenance.json) · [Field audit and sensitivity](../../data/audits/al-madinah-1256/README.md)

[Phase observations](../../data/inputs/al-madinah-1256-phases.csv) · [124 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 111 complete, 13 partial

The 2 cm outer curve reaches 6.71 km from the vent. The model places 74.2% of its median volume beyond the farthest accepted station.

![Al Madinah (Saudi Arabia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 124 of 124 accepted records. The largest gap between station bearings spans 32.3° clockwise from 326.1°. It accounts for **0.00077 km³ (3.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 199 cm at the vent. The nearest accepted site is 0.306 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 110 | 1.491 | 91.7% | 13 | 0.401 | 0.730 |
| Quadrants | 110 | 1.803 | 86.5% | 13 | 0.279 | 0.833 |
| Outer distance band | 24 | 0.998 | 100.0% | 7 | 0.107 | 0.528 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.02462 | 0.006791 | 0.4207 | 0.00624 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0226 and 0.0262 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
