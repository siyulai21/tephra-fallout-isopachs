# Hudson Ho (Patagonia, Chile)

**Eruption age** 17.37 ± 0.07 cal ka BP · **Mapped fallout** Whole primary Ho fallout recorded in lake cores east and northeast of Hudson. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 9 observations · **22.33 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/hudson-ho-reported.csv) · [Fitting CSV](../../data/inputs/hudson-ho-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f25518e6666ac46193bf083eba3659ee8bae293/eruptions/hudson-ho/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/hudson-ho/unco-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-ho/UNCO.md)

[Phase observations](../../data/inputs/hudson-ho-phases.csv) · [9 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 1 partial

The nested contours extend northeast across the lakes. The 2 cm loop encloses all nine stations but 315 degrees of bearings lack observations. The western width and vent thickness are extrapolations. The median at the revised Unco position is 47.04 cm against 60 cm in the core. **The 315.0° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Hudson Ho (Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 9 of 9 accepted records. The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **11.4 km³ (51.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.65e+03 cm at the vent. The nearest accepted site is 85.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 0.724 | 87.5% | 0 | — |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 3 | 0.935 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 22.33 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 8.88 and 72.1 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
