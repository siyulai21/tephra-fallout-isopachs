# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Kurile Lake airfall · 48 sites including three Sea of Okhotsk cores. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 48 observations · **65.31 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kurile-lake-ko-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kurile-lake-ko/komex-provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [66 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 59 complete, 7 partial

The 1 cm line encloses 40 of 48 sites. Both 108 cores plot together at this scale and give a regional prediction of 1.75 cm against remnants of at least 2 and 0.2 cm. At 112-2 the map gives only 5.61 cm against at least 11 cm. Sparse marine controls, distant lake clusters and the untested southern reach limit the volume estimate. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 40/48 records.**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 40 of 48 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.95 km³ (9.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 142 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 40 | 1.583 | 95.5% | 5 | 1.355 |
| Quadrants | 40 | 1.973 | 81.8% | 5 | 1.909 |
| Outer distance band | 11 | 1.296 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 65.31 | 60.99 | 243.4 | 59.13 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 30.7 and 152 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
