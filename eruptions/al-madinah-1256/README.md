# Al Madinah (Saudi Arabia)

**Eruption age** 1256 CE · **Mapped fallout** Composite scoria lapilli and ash fall from the Harrat Rahat fissure. [Dating reference](https://doi.org/10.1007/s00445-014-0890-y)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 124 observations · **0.007554 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/al-madinah-1256-reported.csv) · [Fitting CSV](../../data/inputs/al-madinah-1256-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/24f7d19c09258a77cb5ee225395da5cc4bc0d52f/eruptions/al-madinah-1256/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/al-madinah-1256/provenance.json) · [Field audit and sensitivity](../../data/audits/al-madinah-1256/README.md)

[Phase observations](../../data/inputs/al-madinah-1256-phases.csv) · [124 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 110 complete, 13 partial, 1 unknown

The 16 cm contour misses 21 of 53 qualifying measurements. At M038 the median is 29 cm against 440 cm on the flank of cone 6. The 4 and 8 cm lines enclose TS27 despite its upper limit of 2 cm. The 2 cm loop misses M014 and M049 in the east and the M115 minimum in the southwest. Geographic fold 1 covers 24 of 30 measurements. Of the median volume, 53.8% lies outside the station hull, 41.0% beyond the farthest site and 38.5% below 1 cm. Omitting 14 sub-3 cm records raises the diagnostic estimate by 81%. The power law diverges on an infinite plane.

![Al Madinah (Saudi Arabia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 120 of 124 accepted records. The largest gap between station bearings spans 32.3° clockwise from 326.1°. It accounts for **0.000426 km³ (5.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 29.8 cm 0.0385 km from the vent at 172.5° clockwise from north. The nearest accepted site is 0.287 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 110 | 1.214 | 95.0% | 13 | 0.163 |
| Quadrants | 110 | 1.380 | 92.9% | 13 | 0.181 |
| Outer distance band | 24 | 1.264 | 100.0% | 7 | 0.264 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.007554 | 0.00472 | 4.29 | 0.004247 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.00427 and 0.016 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
