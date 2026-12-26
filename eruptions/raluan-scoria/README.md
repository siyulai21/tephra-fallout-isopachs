# Raluan Scoria (New Britain, Papua New Guinea)

**Eruption age** ~6.9 ka (radiocarbon BP) · **Mapped fallout** Entire basaltic Raluan Scoria Fall Member. [Dating reference](https://doi.org/10.1007/s00445-015-0968-1)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 26 observations · **0.3156 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/raluan-scoria-reported.csv) · [Fitting CSV](../../data/inputs/raluan-scoria-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/raluan-scoria/provenance.json) · [Field audit and sensitivity](../../data/audits/raluan-scoria/README.md)

[Phase observations](../../data/inputs/raluan-scoria-phases.csv) · [26 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 24 complete, 2 partial

Treat the volume as provisional. About 86% lies outside the station hull, including 58% in the unsampled sector. The seven nested contours reach west to southwest. The 4 cm line extends 26.7 km, beyond the farthest 8 cm bed at 21.1 km. The 8 cm line misses R25 and R26. The 16 cm line misses four beds and includes a 10 cm reading. The 32 cm line falls short of R05 and the 64 cm line includes the 60 cm R02 bed. Only the two Adelaide Street sections support the 128 and 256 cm loops. The map gives 437 cm at the 580 cm gully, which also exceeds its geographic 95% prediction interval. The 400 cm street minimum has only 1.8% withheld exceedance probability. Omitting both sections lowers the coarse volume by 33%. Switching from the Kombiu summit to the alternative Palangiangia vent lowers it by 32%. **The 291.2° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Raluan Scoria (New Britain, Papua New Guinea) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 4 cm outer contour encloses 26 of 26 accepted records. The largest gap between station bearings spans 291.2° clockwise from 285.9°. It accounts for **0.183 km³ (58.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.12e+03 cm at the vent. The nearest accepted site is 2.49 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 0.892 | 95.8% | 2 | 2.007 |
| Quadrants | 24 | 0.983 | 100.0% | 2 | 1.093 |
| Outer distance band | 7 | 0.555 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3156 | 0.2688 | 0.3375 | 0.3037 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.2 and 0.502 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
