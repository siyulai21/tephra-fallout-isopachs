# Kolumbo (Aegean Sea, Greece)

**Eruption age** 1650 CE · **Mapped fallout** Primary fallout from all September–December explosions in undivided marine ash beds. [Dating reference](https://doi.org/10.1007/s00445-025-01824-1)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 12 observations · **3.051 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kolumbo-1650-reported.csv) · [Fitting CSV](../../data/inputs/kolumbo-1650-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kolumbo-1650/provenance.json) · [Field audit and sensitivity](../../data/audits/kolumbo-1650/README.md)

[Phase observations](../../data/inputs/kolumbo-1650-phases.csv) · [12 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 10 complete, 2 partial

The 1 cm outline encloses all 12 casts and extends 232 km NNE, beyond the farthest core at 99 km. The 2 cm line misses the western and eastern 2 cm beds at 7 and 35. The 4 cm loop misses the 11 cm bed at 32. The median at 16 is only 5.33 cm against at least 31 cm below the ignimbrite. Omitting 16 raises coarse-grid volume by 48%. All three distal holdouts exceed the upper quartile. About 92.5% of volume lies outside the station hull and 73.5% beyond the farthest core. Marine focusing and uncertain atmospheric transport limit interpretation. Too few consecutive contours support any of the three thinning laws. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Kolumbo (Aegean Sea, Greece) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 12 of 12 accepted records. The largest gap between station bearings spans 122.4° clockwise from 108.7°. It accounts for **0.428 km³ (14.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 6.4 cm 0.752 km from the vent at 6.0° clockwise from north. The nearest accepted site is 10.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.320 | 100.0% | 1 | 3.943 |
| Quadrants | 11 | 1.229 | 100.0% | 1 | 3.360 |
| Outer distance band | 3 | 2.437 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 3.051 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.16 and 9.47 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
