# Kīlauea (Hawaiʻi, USA)

**Eruption age** 11–27 May 1924 · **Mapped fallout** Ash and lapilli fall from the full Halemaʻumaʻu explosion sequence. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2026.108589)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 196 observations · **0.01696 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kilauea-1924-reported.csv) · [Fitting CSV](../../data/inputs/kilauea-1924-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/79b1858d3c53ec4772d3954530c5d0012361845d/eruptions/kilauea-1924/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/kilauea-1924/provenance.json) · [Field audit and sensitivity](../../data/audits/kilauea-1924/README.md)

[Phase observations](../../data/inputs/kilauea-1924-phases.csv) · [196 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 165 complete, 7 partial, 24 unknown

Eight of ten spot depths use provisional figure labels. The 16 cm loop misses 29 of 39 qualifying sites, including most of the thick southern deposits. The 2 cm outline encloses 180 sites but misses J02 to the southwest, where the median gives 1.02 cm against a 20.32 cm minimum. Geographic fold 0 misses both point depths. The median falls below all seven minima and exceeds 21 of 22 upper bounds. Of the integrated volume, 91.4% lies outside the station hull and 70.7% beyond the farthest site. Omitting the Kapāpala road reading reduces the diagnostic estimate by 88%. Using only the keyed classes at all survey disks gives a physically impossible remote maximum. The power law diverges on an infinite plane. Treat the volume as highly uncertain.

![Kīlauea (Hawaiʻi, USA) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 180 of 196 accepted records. The largest gap between station bearings spans 24.7° clockwise from 331.7°. It accounts for **0.000464 km³ (2.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 30.3 cm 0.0306 km from the vent at 96.0° clockwise from north. The nearest accepted site is 0.464 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 1 (1) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 10 | 2.524 | 75.0% | 7 | 2.799 |
| Quadrants | 10 | 2.479 | 75.0% | 7 | 3.213 |
| Outer distance band | 5 | 1.545 | 100.0% | 1 | 8.644 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.01696 | 0.002063 | 0.2166 | 0.002068 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.00523 and 0.0627 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
