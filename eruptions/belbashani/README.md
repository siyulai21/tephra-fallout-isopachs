# Belbaşhanı (Hasandağ, Türkiye)

**Eruption age** ca. 400 ka · **Mapped fallout** Plinian pumice, terminal ash and intercalated pumice falls. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2025.108345)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 17 observations · **18.1 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/belbashani-reported.csv) · [Fitting CSV](../../data/inputs/belbashani-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/belbashani/provenance.json) · [Field audit and sensitivity](../../data/audits/belbashani/README.md)

[Phase observations](../../data/inputs/belbashani-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 6 partial

Extrapolation dominates this estimate. About 93% of the volume lies beyond the farthest section (17.7 km) and 39% in the 175° western gap. The 64 cm loop reaches 62.7 km NNE and encloses all sites, including 54 cm at Altunhisar. The 128 cm line misses BP08, BP13 and BP18. The 256 cm loop contains the three thickest sections. Only BP11 lies inside 512 cm, with 533 cm modeled against 1,160–1,390 cm observed. The held-out quarry range has low predictive probability even though the 95% intervals cover all nine geographic point measurements. Removing four northeastern sites lowers the coarse integral by 80%. The median exceeds the published 0.5–8 km³ pumice estimate. Too few consecutive supported contours constrain the thinning laws.

![Belbaşhanı (Hasandağ, Türkiye) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 64 cm outer contour encloses 17 of 17 accepted records. The largest gap between station bearings spans 174.9° clockwise from 197.6°. It accounts for **7.09 km³ (39.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 813 cm at the vent. The nearest accepted site is 1.72 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 0.829 | 100.0% | 6 | 0.833 |
| Quadrants | 9 | 0.907 | 100.0% | 6 | 0.661 |
| Outer distance band | 4 | 1.203 | 100.0% | 1 | 1.843 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 18.1 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 5.14 and 92.5 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
