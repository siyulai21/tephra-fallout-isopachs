# Santa María (Guatemala)

**Eruption age** 1902–1903 · **Mapped fallout** Plinian pumice, alternating sands and late ash. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2020.107167)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 73 observations · **22 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/santa-maria-1902-reported.csv) · [Fitting CSV](../../data/inputs/santa-maria-1902-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1abcb56ee72d7f402c838b5911350b4ff17ffb7f/eruptions/santa-maria-1902/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/santa-maria-1902/provenance.json) · [Field audit and sensitivity](../../data/audits/santa-maria-1902/README.md)

[Phase observations](../../data/inputs/santa-maria-1902-phases.csv) · [74 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 42 complete, 32 partial

The 1 cm outer curve reaches 420 km from the vent. The model places 65.2% of its median volume beyond the farthest accepted station. **The 1 cm line encloses only 52/73 records.**

![Santa María (Guatemala) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 52 of 73 accepted records. The largest gap between station bearings spans 61.8° clockwise from 67.0°. It accounts for **0.153 km³ (0.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 149 cm at the vent. The nearest accepted site is 0.912 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.909 | 91.7% | 32 | 0.811 | 1.358 |
| Quadrants | 35 | 6.420 | 41.4% | 32 | 1.636 | 3.141 |
| Outer distance band | 17 | 1.945 | 94.1% | 0 | — | 1.580 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 22 | 7.906 | 21.01 | 8.594 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 16.4 and 24.2 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
