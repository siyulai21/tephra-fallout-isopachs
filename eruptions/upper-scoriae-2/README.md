# Upper Scoriae 2 (Santorini, Greece)

**Eruption age** 54 ± 3 ka · **Mapped fallout** US2-A pumice and undifferentiated marine fallout (CA10 and tentative upper X-1). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 24 observations · **11.33 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/upper-scoriae-2-reported.csv) · [Fitting CSV](../../data/inputs/upper-scoriae-2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/upper-scoriae-2/provenance.json) · [Field audit and sensitivity](../../data/audits/upper-scoriae-2/README.md)

[Phase observations](../../data/inputs/upper-scoriae-2-phases.csv) · [24 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 13 partial

Treat the bulk estimate as provisional. About 97% lies outside the station hull and 68% beyond the farthest core (149 km). The 4 cm line reaches 172 km WSW but misses P53-1 to the east. Holding out that sector gives 0.22 cm there against 5 cm observed. At intermediate scale the western core records 12–13 cm between two 8 cm loops. The detached loop surrounds no station. Near the vent the 16 and 32 cm lines include all readings at least that thick. The 64 cm loop includes Skaros (50 cm) and misses D06 (at least 75 cm). Removing the two farthest cores halves the coarse integral. The estimate exceeds the published 5.8 km³ of bulk fall. The power law and Weibull agree because the Weibull scale is unresolved.

![Upper Scoriae 2 (Santorini, Greece) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 4 cm outer contour encloses 23 of 24 accepted records. The largest gap between station bearings spans 100.3° clockwise from 267.5°. It accounts for **2.77 km³ (24.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 110 cm 0.146 km from the vent at 45.0° clockwise from north. The nearest accepted site is 2.06 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 0.956 | 100.0% | 12 | 1.223 |
| Quadrants | 11 | 0.944 | 100.0% | 12 | 1.139 |
| Outer distance band | 5 | 1.901 | 100.0% | 1 | 1.362 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 11.33 | 0.2003 | 71.27 | 71.27 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 3.81 and 38.6 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
