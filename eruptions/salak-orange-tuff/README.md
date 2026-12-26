# Salak Orange Tuff (West Java, Indonesia)

**Eruption age** 34.3–17.2 cal ka BP · **Mapped fallout** Whole primary Orange Tuff fall at terrain-registered field sites. [Dating reference](https://doi.org/10.1007/s00445-019-1292-y)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 102 observations · **3.56 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/salak-orange-tuff-reported.csv) · [Fitting CSV](../../data/inputs/salak-orange-tuff-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8e1fcc85e9e1bf4c44752b8a70388336d47f8327/eruptions/salak-orange-tuff/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/salak-orange-tuff/provenance.json) · [Field audit and sensitivity](../../data/audits/salak-orange-tuff/README.md)

[Phase observations](../../data/inputs/salak-orange-tuff-phases.csv) · [102 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 73 complete, 29 partial

The 32 cm outer curve reaches 43.7 km from the vent. The model places 63.2% of its median volume beyond the farthest accepted station.

![Salak Orange Tuff (West Java, Indonesia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 32 cm outer contour encloses 96 of 102 accepted records. The largest gap between station bearings spans 37.4° clockwise from 6.0°. It accounts for **0.125 km³ (3.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 395 cm at the vent. The nearest accepted site is 5.36 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.484 | 92.3% | 29 | 1.198 | 0.757 |
| Quadrants | 69 | 1.200 | 100.0% | 29 | 1.145 | 0.543 |
| Outer distance band | 19 | 1.090 | 94.7% | 6 | 0.663 | 0.393 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 3.56 | 2.063 | 1213 | 1.78 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 3.33 and 3.87 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
