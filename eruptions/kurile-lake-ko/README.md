# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Kurile Lake airfall · 49 sites including Onekotan and three offshore cores. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 49 observations · **67.96 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kurile-lake-ko-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kurile-lake-ko/onekotan-provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [67 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 60 complete, 7 partial

The 1 cm display floor includes only 41 of 49 sites. The southern turn reaches Onekotan, where the 8.83 cm median lies within the 7–11 cm log estimate. Its continuation past the island and the far northern closure lack comparable constraints. Keep the coverage warning. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 41/49 records.**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 41 of 49 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.85 km³ (8.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 142 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 2 (2) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 40 | 1.595 | 95.6% | 5 | 1.617 |
| Quadrants | 40 | 2.012 | 81.1% | 5 | 1.966 |
| Outer distance band | 12 | 1.328 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 67.96 | 63.6 | 255.8 | 61.56 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 32.9 and 151 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
