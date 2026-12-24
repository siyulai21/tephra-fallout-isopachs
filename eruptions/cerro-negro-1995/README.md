# Cerro Negro (Nicaragua)

**Eruption age** 29 May–6 December 1995 · **Mapped fallout** Primary ash and scoria fall across the full 1995 sequence. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=344070&vtab=Eruptions)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 83 observations · **0.003897 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cerro-negro-1995-reported.csv) · [Fitting CSV](../../data/inputs/cerro-negro-1995-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/cc88d77707dea45c151218f0f8aaba049f6127f5/eruptions/cerro-negro-1995/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/cerro-negro-1995/provenance.json) · [Field audit and sensitivity](../../data/audits/cerro-negro-1995/README.md)

[Phase observations](../../data/inputs/cerro-negro-1995-phases.csv) · [83 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 83 partial, 0 unknown

All 83 observations are partial-sequence minima. Only Malpaisillo constrains the June ash. In the earlier sensitivity test, omitting it lowers the diagnostic volume by 25%. The western fan follows the main dispersal direction, but the median undershoots 59 minima. At K59 it gives 5.4 cm against 49 cm observed. The 4 cm contour misses 11 of 34 qualifying sections. Geographic fold 3 has an exceedance loss of 4.87. About 57% of the integral lies outside the station hull. The power-law tail diverges on an infinite plane. Treat the volume as uncertain. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 58/83 records.**

![Cerro Negro (Nicaragua) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 58 of 83 accepted records. The largest gap between station bearings spans 151.7° clockwise from 14.1°. It accounts for **0.000497 km³ (12.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 7.06 cm 0.0641 km from the vent at 283.5° clockwise from north. The nearest accepted site is 0.468 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 83 | 2.016 |
| Quadrants | 0 | — | — | 83 | 1.704 |
| Outer distance band | 0 | — | — | 21 | 0.863 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.003897 | 0.002469 | 2.256 | 0.002156 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.00227 and 0.00708 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
