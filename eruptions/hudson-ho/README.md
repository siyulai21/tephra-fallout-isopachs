# Hudson Ho (Patagonia, Chile)

**Eruption age** 17.37 ± 0.07 cal ka BP · **Mapped fallout** Whole primary Ho fallout recorded in lake cores east and northeast of Hudson. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 9 observations · **22.17 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/hudson-ho-reported.csv) · [Fitting CSV](../../data/inputs/hudson-ho-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f25518e6666ac46193bf083eba3659ee8bae293/eruptions/hudson-ho/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/hudson-ho/provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-ho/README.md)

[Phase observations](../../data/inputs/hudson-ho-phases.csv) · [9 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 7 complete, 0 partial, 2 unknown

Eight lake cores lie 85–107 km east to northeast. The 2 cm line just includes the disputed Shaman bed at 215 km (2.08 cm modeled). The 32 cm contour separates the seven thicker records from Élida and Shaman. At 64 cm it misses Churrasco, Mellizas and Tranquilo and encloses El Toro (50 cm). No proximal record constrains the 16.3 m peak. The western closure depends on extrapolation and 97.5% of the median volume lies outside the site hull. Basin focusing may affect bed thicknesses. Omitting El Toro raises the coarse volume estimate by 66%. The three classical laws lack enough supported contours. One of two measurements falls outside the 95% interval in the Quijada–Élida holdout. All three distal records fall inside 95% but just one inside 50%. All nine lie in one quadrant. Only outer holdouts are feasible. **The 315.0° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Hudson Ho (Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 9 of 9 accepted records. The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **11.3 km³ (51.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.63e+03 cm at the vent. The nearest accepted site is 85.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 0.726 | 87.5% | 0 | — |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 3 | 0.940 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 22.17 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 8.84 and 71.5 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
