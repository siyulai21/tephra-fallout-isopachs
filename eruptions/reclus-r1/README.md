# Reclús R1 (southern Patagonia, Chile and Argentina)

**Eruption age** ~14.9 cal ka BP · **Mapped fallout** Whole primary R1 fall, including three successive beds at Lago Dorotea. [Dating reference](https://doi.org/10.5027/andgeoV38n1-a06)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 31 observations · **11.22 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/reclus-r1-reported.csv) · [Fitting CSV](../../data/inputs/reclus-r1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a1187a5dc632c401d663555e5641e27e019895be/eruptions/reclus-r1/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/reclus-r1/skyring-provenance.json) · [Field audit and sensitivity](../../data/audits/reclus-r1/README.md)

[Phase observations](../../data/inputs/reclus-r1-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 2 partial

The field fans southeast through the Chilean and Argentine sections. The new 0.2 cm Sky-E1 bed is far thinner than the 3.69 cm median at its position. Roughly 318 degrees of bearings remain unsampled. All 31 sites lie inside the 1 cm outline and quadrants lack an eligible split. Inspect the mapped width and offshore reach as extrapolations. **The 318.3° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Reclús R1 (southern Patagonia, Chile and Argentina) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 31 of 31 accepted records. The largest gap between station bearings spans 318.3° clockwise from 149.5°. It accounts for **5.75 km³ (51.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 99.9 cm 4.87 km from the vent at 129.0° clockwise from north. The nearest accepted site is 86.7 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 26 | 1.359 | 96.4% | 1 | 1.309 |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 6 | 0.906 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 11.22 | 9.649 | 20.63 | 9.852 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 5.88 and 24.2 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
