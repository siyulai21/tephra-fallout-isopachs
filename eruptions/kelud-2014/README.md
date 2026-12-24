# Kelud (Indonesia)

**Eruption age** 13–14 February 2014 · **Mapped fallout** Main pumice, early and late ash fall. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2017.03.002)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 148 observations · **0.1903 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kelud-2014-reported.csv) · [Fitting CSV](../../data/inputs/kelud-2014-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d20f38b3a117fcfb8bf0214430b62e3e8f83726/eruptions/kelud-2014/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kelud-2014/provenance.json) · [Field audit and sensitivity](../../data/audits/kelud-2014/README.md)

[Phase observations](../../data/inputs/kelud-2014-phases.csv) · [148 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 95 complete, 4 partial, 49 unknown

The 1 cm outline extends 53 km WNW with the main fan but encloses only 85 of 148 sites. The 8–16 cm contours turn NE toward the B and D sections. The median gives 18.9 cm at M217 (≥37), 17.9 cm at M334 (31) and 0.18 cm in south Yogyakarta (2). It exceeds five ceilings and misses ten ranges. Quadrant coverage is 57.2%, including a southeast fold with just one measured bed. About 36% of the volume lies beyond the last station. In the earlier test, omitting the nine westernmost sites cuts the diagnostic integral by two thirds. Treat the far-field volume and the power-law (1.98 km³) and Weibull (1.98 km³) extrapolations cautiously. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 85/148 records.**

![Kelud (Indonesia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 85 of 148 accepted records. The largest gap between station bearings spans 41.7° clockwise from 143.6°. It accounts for **0.000718 km³ (0.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 20.1 cm 2.36 km from the vent at 10.5° clockwise from north. The nearest accepted site is 1.81 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 119 | 1.374 | 93.9% | 4 | 0.766 |
| Quadrants | 119 | 2.451 | 57.2% | 4 | 0.916 |
| Outer distance band | 19 | 1.705 | 84.2% | 1 | 1.336 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.1903 | 0.143 | 1.98 | 1.98 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.109 and 0.357 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
