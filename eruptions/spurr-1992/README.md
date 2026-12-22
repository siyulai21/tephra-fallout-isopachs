# Mount Spurr, Crater Peak (Alaska)

**Eruption age** 1992 CE · **Mapped fallout** June, August and September primary fallout, partial-section minima. [Dating reference](https://doi.org/10.3133/ofr01370)

## Primary reconstruction

**[Angular Reach + transport trend](../../docs/methods/angular-reach.md)** · 61 observations · **0.736 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/spurr-1992-sequence-reported.csv) · [Fitting CSV](../../data/inputs/spurr-1992-sequence-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Phase observations](../../data/inputs/spurr-1992-phases.csv) · [Field provenance](../../data/audits/spurr-1992/provenance.json) · [Field audit and sensitivity](../../data/audits/spurr-1992/README.md)

All 61 sites give minima. No complete 1992 thicknesses are available for measured coverage. The 32 cm loop includes J1, but the 16 cm line misses both eastern August minima at A9 and A10. The 4–8 cm contours merge the distinct dispersal axes. The 1 cm line reaches 47.4 km toward 339°, west of the June transect, and misses four minima of at least 1 cm. Treat the bulk volume cautiously. 76.0% lies outside the site convex hull, 40.4% beyond the farthest site and 91.5% below 1 cm. The USGS episode estimates sum to 0.152 km³. Omitting the distant June report at Manley Hot Springs lowers the model estimate to 0.480 km³. The power law has a divergent infinite-plane tail and the Weibull scale is unidentified. **The 1 cm line encloses only 24/61 records.**

![Mount Spurr, Crater Peak (Alaska) at full, proximal and intermediate scales](results/angular-reach+transport-trend/deposit.png)

The 1 cm outer contour encloses 24 of 61 accepted records. The largest gap between station bearings spans 235.1° clockwise from 114.2°. It accounts for **0.179 km³ (24.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 38.9 cm at the vent. The nearest accepted site is 0.663 km from this peak. Check the [station predictions](results/angular-reach+transport-trend/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+transport-trend/support.json) · [Each contour and its field support](results/angular-reach+transport-trend/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 61 | 1.661 |
| Quadrants | 0 | — | — | 61 | 1.022 |
| Outer distance band | 0 | — | — | 16 | 2.204 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+transport-trend/folds.csv) · [Fit diagnostics](results/angular-reach+transport-trend/report.json) · [Map checks](results/angular-reach+transport-trend/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.736 | 0.7106 | 8.719 | 8.719 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.363 and 1.71 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+transport-trend/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+transport-trend/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+transport-trend/median-grid.npz) · [Reconstruction files](results/angular-reach+transport-trend/README.md)
