# Santa María (Guatemala)

**Eruption age** 1902–1903 · **Mapped fallout** Plinian pumice, alternating sands and late ash. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2020.107167)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 73 observations · **5.74 km³ of bulk fallout** includes 5.239 km³ inside the 0.125 cm isopach and 0.5009 km³ (8.7%) in the segmented exponential tail. The quarter-perimeter screen retains 40 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.652 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 5.74 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/santa-maria-1902-reported.csv) · [Fitting CSV](../../data/inputs/santa-maria-1902-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1abcb56ee72d7f402c838b5911350b4ff17ffb7f/eruptions/santa-maria-1902/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/santa-maria-1902/provenance.json) · [Field audit and sensitivity](../../data/audits/santa-maria-1902/README.md)

[Phase observations](../../data/inputs/santa-maria-1902-phases.csv) · [74 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 42 complete, 32 partial

The proximal contours open northwest and the thin end broadens offshore. The half-centimetre boundary crosses long gaps between field localities and excludes many thin reports. **The 0.5 cm line encloses only 54/73 records.**

![Santa María (Guatemala) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 54 of 73 accepted records. The largest gap between station bearings spans 61.8° clockwise from 67.0°. It accounts for **0.0452 km³ (0.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 187 cm at the vent. The nearest accepted site is 0.912 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.163 | 85.0% | 32 | 0.555 | 1.439 |
| Quadrants | 35 | 4.961 | 55.1% | 32 | 1.389 | 3.217 |
| Outer distance band | 17 | 2.034 | 88.2% | 0 | — | 1.566 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 7.942 | 5.672 | 11.7 | 5.537 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.22 and 17 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
