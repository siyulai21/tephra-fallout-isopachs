# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** MB2 fallout · 31 sites including two 2004 fjord cores. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 31 observations · **8.023 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/monte-burney-mb2-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/steinke-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/README.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 1 partial

The two fjord cores extend control to the south and southwest. The 2 and 4 cm contours bend tightly near the vent and widen to the southeast. The 265 degree gap leaves the outer reach poorly constrained. The median at Parlamento is 7.3 cm against 14 cm logged. **The 265.4° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 30 of 31 accepted records. The largest gap between station bearings spans 265.4° clockwise from 199.6°. It accounts for **1.15 km³ (14.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 8.09 cm 67.1 km from the vent at 165.0° clockwise from north. The nearest accepted site is 19.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 5 (2) | 1 (1) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.485 | 83.3% | 1 | 0.324 |
| Quadrants | 27 | 2.293 | 100.0% | 1 | 0.342 |
| Outer distance band | 8 | 1.241 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 8.023 | 6.241 | 419.7 | 4.543 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.73 and 14.7 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
