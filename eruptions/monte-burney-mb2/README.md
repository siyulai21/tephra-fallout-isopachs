# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** Whole primary MB2 fallout, including terrestrial, lake and marine sections. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 29 observations · **6.684 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/monte-burney-mb2-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/skyring-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/README.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [29 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 28 complete, 1 partial

The 2 cm outline encloses 28 of 29 sites along the southeast plume. The fit smooths over the 21.5 cm SK1 fjord bed (4.82 cm median) and overpredicts the 2 cm VO1 bed (7.09 cm). The 296° gap leaves the western reach largely unconstrained. Geographic loss is 1.329 and the eight outer measurements include ORO. **The 296.5° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 28 of 29 accepted records. The largest gap between station bearings spans 296.5° clockwise from 168.6°. It accounts for **1.45 km³ (21.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 8.07 cm 13.8 km from the vent at 135.0° clockwise from north. The nearest accepted site is 31.1 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 25 | 1.329 | 90.8% | 1 | 0.177 |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 8 | 1.288 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 6.684 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.11 and 11.6 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
