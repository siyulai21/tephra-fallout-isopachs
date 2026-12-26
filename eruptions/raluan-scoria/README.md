# Raluan Scoria (New Britain, Papua New Guinea)

**Eruption age** ~6.9 ka (radiocarbon BP) · **Mapped fallout** Entire basaltic Raluan Scoria Fall Member. [Dating reference](https://doi.org/10.1007/s00445-015-0968-1)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 26 observations · **0.2032 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/raluan-scoria-reported.csv) · [Fitting CSV](../../data/inputs/raluan-scoria-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/raluan-scoria/provenance.json) · [Field audit and sensitivity](../../data/audits/raluan-scoria/README.md)

[Phase observations](../../data/inputs/raluan-scoria-phases.csv) · [26 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 24 complete, 2 partial

The 4 cm outer curve reaches 28.1 km from the vent. The model places 27.6% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 1 held-out fold.**

![Raluan Scoria (New Britain, Papua New Guinea) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 26 of 26 accepted records. The largest gap between station bearings spans 291.2° clockwise from 285.9°. It accounts for **0.0578 km³ (28.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 545 cm at the vent. The nearest accepted site is 2.49 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.569 | 91.7% | 2 | 5.846 | 0.585 |
| Quadrants | 2 | 0.806 | 100.0% | 0 | — | 0.372 |
| Outer distance band | 7 | 0.763 | 100.0% | 0 | — | 0.334 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2032 | 0.1485 | 0.1668 | 0.1668 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.179 and 0.229 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
