# Kīlauea (Hawaiʻi, USA)

**Eruption age** 11–27 May 1924 · **Mapped fallout** Ash and lapilli fall from the full Halemaʻumaʻu explosion sequence. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2026.108589)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 196 observations · **0.01105 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kilauea-1924-reported.csv) · [Fitting CSV](../../data/inputs/kilauea-1924-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/79b1858d3c53ec4772d3954530c5d0012361845d/eruptions/kilauea-1924/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kilauea-1924/provenance.json) · [Field audit and sensitivity](../../data/audits/kilauea-1924/README.md)

[Phase observations](../../data/inputs/kilauea-1924-phases.csv) · [196 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 186 complete, 10 partial

The 1 cm outer curve reaches 6.65 km from the vent. The model places 48.4% of its median volume beyond the farthest accepted station.

![Kīlauea (Hawaiʻi, USA) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 194 of 196 accepted records. The largest gap between station bearings spans 24.7° clockwise from 331.7°. It accounts for **0.000407 km³ (3.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 82.8 cm at the vent. The nearest accepted site is 0.489 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 6.476 | 75.0% | 7 | 3.773 | 1.367 |
| Quadrants | 10 | 7.183 | 75.0% | 7 | 4.524 | 1.527 |
| Outer distance band | 5 | 4.963 | 80.0% | 1 | 14.999 | 1.460 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.01105 | 0.001933 | 0.009802 | 0.002034 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0102 and 0.0117 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
