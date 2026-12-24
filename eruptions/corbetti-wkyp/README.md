# Corbetti (Ethiopia)

**Eruption age** 1.2–1.6 ka BP · **Mapped fallout** Wendo Koshe Younger Pumice and its distal ash. [Dating reference](https://doi.org/10.1016/j.quascirev.2025.109685)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 44 observations · **4.579 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/corbetti-wkyp-reported.csv) · [Fitting CSV](../../data/inputs/corbetti-wkyp-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b07c29e283b5d4141260e5f30dfc4a0275aea4cb/eruptions/corbetti-wkyp/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/corbetti-wkyp/provenance.json) · [Field audit and sensitivity](../../data/audits/corbetti-wkyp/README.md)

[Phase observations](../../data/inputs/corbetti-wkyp-phases.csv) · [44 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 13 complete, 8 partial, 23 unknown

The 256 cm loop contains both thickest sections but smooths CB43 from 495 to 261 cm. The 128 cm line misses three measurements east of Urji and the MER018 minimum. The 1 cm line reaches 190 km toward 61.5° yet misses Babogaya. The 2 cm line misses Haro Kori and Wergoba. Outer-band intervals cover 7 of 9 measured beds. In the earlier sensitivity test, omitting these three lake and wetland records together reduces the diagnostic volume from 4.58 to 2.44 km³. The correlations and distal fall remain uncertain. Of the median volume, 36.1% lies outside the site hull, 20.0% beyond the farthest site and 25.8% below 1 cm. The power law diverges on an infinite plane. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Corbetti (Ethiopia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 41 of 44 accepted records. The largest gap between station bearings spans 98.6° clockwise from 244.7°. It accounts for **0.807 km³ (17.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 308 cm 3.19 km from the vent at 141.0° clockwise from north. The nearest accepted site is 2.6 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 1.400 | 94.1% | 8 | 0.375 |
| Quadrants | 34 | 1.438 | 98.6% | 8 | 0.331 |
| Outer distance band | 9 | 2.090 | 77.8% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 4.579 | 3.758 | 9.786 | 4.065 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 2.74 and 8.27 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
