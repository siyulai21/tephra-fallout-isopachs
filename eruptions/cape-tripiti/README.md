# Cape Tripiti (Santorini, Greece)

**Eruption age** ca. 27.5 ka BP · **Mapped fallout** Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 8 observations · **1.366 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cape-tripiti-reported.csv) · [Fitting CSV](../../data/inputs/cape-tripiti-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cape-tripiti/provenance.json) · [Field audit and sensitivity](../../data/audits/cape-tripiti/README.md)

[Phase observations](../../data/inputs/cape-tripiti-phases.csv) · [8 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 6 complete, 2 partial

The 2 cm outer curve reaches 152 km from the vent. The model places 50.9% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 6 held-out folds.**

![Cape Tripiti (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 8 of 8 accepted records. The largest gap between station bearings spans 131.3° clockwise from 152.1°. It accounts for **0.0937 km³ (6.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 12.5 cm at the vent. The nearest accepted site is 4.8 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 0 | — | — |
| Quadrants | 0 | — | — | 0 | — | — |
| Outer distance band | 0 | — | — | 0 | — | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 1.366 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.16 and 1.61 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
