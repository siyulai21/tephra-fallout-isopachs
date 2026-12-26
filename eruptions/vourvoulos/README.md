# Vourvoulos (Santorini, Greece)

**Eruption age** 126.5 ± 2.9 ka · **Mapped fallout** V-A pumice fall and probable undifferentiated LC21 ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 30 observations · **0.7559 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/vourvoulos-reported.csv) · [Fitting CSV](../../data/inputs/vourvoulos-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/vourvoulos/provenance.json) · [Field audit and sensitivity](../../data/audits/vourvoulos/README.md)

[Phase observations](../../data/inputs/vourvoulos-phases.csv) · [30 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 0 partial

The 4 cm outer curve reaches 16.6 km from the vent. The model places 57.9% of its median volume beyond the farthest accepted station.

![Vourvoulos (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 29 of 30 accepted records. The largest gap between station bearings spans 88.9° clockwise from 15.8°. It accounts for **0.224 km³ (29.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 391 cm at the vent. The nearest accepted site is 2.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 30 | 2.523 | 81.2% | 0 | — | 1.238 |
| Quadrants | 30 | 2.544 | 84.1% | 0 | — | 1.286 |
| Outer distance band | 8 | 1.633 | 87.5% | 0 | — | 0.730 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.7559 | 0.1185 | 0.1371 | 0.1343 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.559 and 0.852 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
