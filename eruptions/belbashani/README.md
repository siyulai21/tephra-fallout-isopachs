# Belbaşhanı (Hasandağ, Türkiye)

**Eruption age** ca. 400 ka · **Mapped fallout** Plinian pumice, terminal ash and intercalated pumice falls. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2025.108345)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **5.846 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/belbashani-reported.csv) · [Fitting CSV](../../data/inputs/belbashani-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/belbashani/provenance.json) · [Field audit and sensitivity](../../data/audits/belbashani/README.md)

[Phase observations](../../data/inputs/belbashani-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 6 partial

The 64 cm outer curve reaches 30.8 km from the vent. The model places 85.0% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 1 held-out fold.**

![Belbaşhanı (Hasandağ, Türkiye) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 64 cm outer contour encloses 16 of 17 accepted records. The largest gap between station bearings spans 174.9° clockwise from 197.6°. It accounts for **0.573 km³ (9.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 467 cm at the vent. The nearest accepted site is 1.72 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 3.259 | 83.3% | 6 | 2.306 | 1.077 |
| Quadrants | 3 | 2.873 | 25.0% | 1 | 1.341 | 1.468 |
| Outer distance band | 4 | 0.850 | 100.0% | 1 | 1.678 | 0.451 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 5.846 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 3.42 and 6.92 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
