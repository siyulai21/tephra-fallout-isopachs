# Reclús R1 (southern Patagonia, Chile and Argentina)

**Eruption age** ~14.9 cal ka BP · **Mapped fallout** Whole primary R1 fall, including three successive beds at Lago Dorotea. [Dating reference](https://doi.org/10.5027/andgeoV38n1-a06)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 31 observations · **22.88 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/reclus-r1-reported.csv) · [Fitting CSV](../../data/inputs/reclus-r1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a1187a5dc632c401d663555e5641e27e019895be/eruptions/reclus-r1/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/reclus-r1/skyring-provenance.json) · [Field audit and sensitivity](../../data/audits/reclus-r1/README.md)

[Phase observations](../../data/inputs/reclus-r1-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 2 partial

The 1 cm outer curve reaches 749 km from the vent. The model places 61.0% of its median volume beyond the farthest accepted station.

![Reclús R1 (southern Patagonia, Chile and Argentina) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 31 of 31 accepted records. The largest gap between station bearings spans 318.3° clockwise from 149.5°. It accounts for **8.04 km³ (35.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 32.8 cm at the vent. The nearest accepted site is 91.5 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 26 | 1.858 | 82.1% | 1 | 6.237 | 0.921 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 6 | 1.276 | 100.0% | 0 | — | 0.398 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 22.88 | 11.82 | 91.31 | 11.17 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 19.8 and 25.8 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
