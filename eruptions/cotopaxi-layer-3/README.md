# Cotopaxi Layer 3 (Ecuador)

**Eruption age** 820 ± 80 yr BP · **Mapped fallout** Entire Layer 3 pumice fall including the upper lithic-rich bed. [Dating reference](https://doi.org/10.1029/2021GC009991)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 18 observations · **0.5732 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cotopaxi-layer-3-reported.csv) · [Fitting CSV](../../data/inputs/cotopaxi-layer-3-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cotopaxi-layer-3/provenance.json) · [Field audit and sensitivity](../../data/audits/cotopaxi-layer-3/README.md)

[Phase observations](../../data/inputs/cotopaxi-layer-3-phases.csv) · [18 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 18 complete, 0 partial

The westward contours follow the published traverses. Every accepted station lies west of the vent, so the upwind side depends on the shape assumption. The model places 38.8% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 1 held-out fold.**

![Cotopaxi Layer 3 (Ecuador) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 16 cm outer contour encloses 18 of 18 accepted records. The largest gap between station bearings spans 286.6° clockwise from 312.2°. It accounts for **0.0581 km³ (10.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 219 cm at the vent. The nearest accepted site is 8.05 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 1.258 | 100.0% | 0 | — | 0.695 |
| Quadrants | 7 | 0.881 | 100.0% | 0 | — | 0.493 |
| Outer distance band | 5 | 1.261 | 100.0% | 0 | — | 0.642 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.5732 | 0.5689 | 11.06 | 0.5255 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.483 and 0.819 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
