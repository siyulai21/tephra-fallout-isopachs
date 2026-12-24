# Salak Orange Tuff (West Java, Indonesia)

**Eruption age** 34.3–17.2 cal ka BP · **Mapped fallout** Whole primary Orange Tuff fall at terrain-registered field sites. [Dating reference](https://doi.org/10.1007/s00445-019-1292-y)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 102 observations · **2.383 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/salak-orange-tuff-reported.csv) · [Fitting CSV](../../data/inputs/salak-orange-tuff-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8e1fcc85e9e1bf4c44752b8a70388336d47f8327/eruptions/salak-orange-tuff/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/salak-orange-tuff/provenance.json) · [Field audit and sensitivity](../../data/audits/salak-orange-tuff/README.md)

[Phase observations](../../data/inputs/salak-orange-tuff-phases.csv) · [102 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 29 partial, 73 unknown

The linked transport-trend grid and catalogue grid agree at 2.383 km³. The 32 cm outline encloses 97/102 sites but misses A019 and runs west to 31 km. At 64 cm it misses two measurements including A035 (100 cm against 54 cm modeled) and two minima. The 128 cm line misses 12 readings and six minima and conflicts with A015 and A021. At A044 the median gives 247 cm against 500 cm measured. No field site lies within 5.35 km of the crater. About 62% of volume lies outside the site hull and 44% beyond 24.8 km. 18 of 19 measured beds fall inside the outer holdout intervals. The power law puts 1,083 km³ in the unsupported tail and is unusable. The map positions and close pairs remain provisional pending the station register.

![Salak Orange Tuff (West Java, Indonesia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 32 cm outer contour encloses 97 of 102 accepted records. The largest gap between station bearings spans 37.4° clockwise from 6.0°. It accounts for **0.189 km³ (7.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 266 cm 5.29 km from the vent at 255.0° clockwise from north. The nearest accepted site is 2.05 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 0.925 | 98.5% | 29 | 0.874 |
| Quadrants | 69 | 0.885 | 99.2% | 29 | 0.920 |
| Outer distance band | 19 | 1.017 | 94.7% | 6 | 0.715 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 2.383 | 1.758 | 1083 | 1.407 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.61 and 3.8 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
