# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** Whole primary MB2 fallout, including terrestrial, lake and marine sections. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 27 observations · **8.895 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/monte-burney-mb2-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/README.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [27 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 0 partial, 11 unknown

All 27 sections lie 42–333 km southeast. The 2 cm loop separates San Martín (1 cm) from the 26 thicker records. The 4 cm loop misses OT, PU, RG, PY, LL and MD07-3132, where the marine bed measures 8 cm against a modeled 3.69 cm. The 8 cm loop misses Sky-1, the marine bed and narrowly LMP1, yet includes GC-2 (4 cm) and CH1 (6 cm). Both 10 cm floors exceed the local medians. The near-vent field lacks a dated proximal section. Basin focusing and repeated rounded positions matter. The 2 cm line contracts from 320 to 154 km due south while its southeast tip stays near 466 km. About 91% of volume lies outside the site hull and 55% beyond the last site. The estimate exceeds the 2.8 ± 0.3 km³ of Kilian et al. (2003). The 599 km³ power-law extrapolation is implausible. Only one of seven distal measurements falls within the central 50% interval and six within 95%. No quadrant has a training complement. **The 296.5° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 26 of 27 accepted records. The largest gap between station bearings spans 296.5° clockwise from 168.6°. It accounts for **1.84 km³ (20.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 10 cm 11.9 km from the vent at 139.5° clockwise from north. The nearest accepted site is 31.8 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 23 | 0.867 | 100.0% | 2 | 0.436 |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 7 | 1.672 | 85.7% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 8.895 | 7.712 | 599.4 | 5.641 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.84 and 17.7 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
