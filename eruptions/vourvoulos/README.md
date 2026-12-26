# Vourvoulos (Santorini, Greece)

**Eruption age** 126.5 ± 2.9 ka · **Mapped fallout** V-A pumice fall and probable undifferentiated LC21 ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 30 observations · **0.4137 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/vourvoulos-reported.csv) · [Fitting CSV](../../data/inputs/vourvoulos-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/vourvoulos/provenance.json) · [Field audit and sensitivity](../../data/audits/vourvoulos/README.md)

[Phase observations](../../data/inputs/vourvoulos-phases.csv) · [30 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 0 partial

The bulk estimate is provisional. About 87% lies outside the site hull and 23% beyond LC21. The 4 cm outline encloses all 29 island sections but reaches 32 km east into unsurveyed water. The 8 cm line misses three southern beds. The 16 cm line includes a 13 cm bed and the 32 cm loop separates the thicker stations well. The 64 cm loop misses six of eight thick sections. Phira Quarry gives 100 cm against 42 cm mapped. Geographic intervals miss three southern beds and the proposed LC21 correlate. Omitting LC21 halves the coarse integral. The vent is a northern basin proxy. Using the modern volcano reference raises the coarse estimate sevenfold. The power law adds 3.45 km³ distally and diverges on an infinite plane.

![Vourvoulos (Santorini, Greece) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 4 cm outer contour encloses 29 of 30 accepted records. The largest gap between station bearings spans 88.9° clockwise from 15.8°. It accounts for **0.158 km³ (38.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 131 cm at the vent. The nearest accepted site is 2.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 30 | 1.239 | 86.2% | 0 | — |
| Quadrants | 30 | 0.820 | 100.0% | 0 | — |
| Outer distance band | 8 | 0.965 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.4137 | 0.196 | 3.584 | 0.2135 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.184 and 1.17 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
