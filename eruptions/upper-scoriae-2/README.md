# Upper Scoriae 2 (Santorini, Greece)

**Eruption age** 54 ± 3 ka · **Mapped fallout** US2-A pumice and undifferentiated marine fallout (CA10 and tentative upper X-1). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 24 observations · **9.279 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/upper-scoriae-2-reported.csv) · [Fitting CSV](../../data/inputs/upper-scoriae-2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/upper-scoriae-2/provenance.json) · [Field audit and sensitivity](../../data/audits/upper-scoriae-2/README.md)

[Phase observations](../../data/inputs/upper-scoriae-2-phases.csv) · [24 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 13 partial

The 4 cm outer curve reaches 127 km from the vent. The model places 78.2% of its median volume beyond the farthest accepted station.

![Upper Scoriae 2 (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 4 cm outer contour encloses 23 of 24 accepted records. The largest gap between station bearings spans 100.3° clockwise from 267.5°. It accounts for **0.28 km³ (3.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 707 cm at the vent. The nearest accepted site is 2.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.481 | 100.0% | 12 | 1.233 | 0.738 |
| Quadrants | 11 | 1.545 | 93.8% | 12 | 1.864 | 0.777 |
| Outer distance band | 5 | 2.429 | 100.0% | 1 | 0.956 | 1.402 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 9.279 | 1.291 | 507.4 | 507.4 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 7.49 and 10.6 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
