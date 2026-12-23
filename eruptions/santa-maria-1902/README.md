# Santa María (Guatemala)

**Eruption age** 1902–1903 · **Mapped fallout** Plinian pumice, alternating sands and late ash. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2020.107167)

## Primary reconstruction

**[Angular Reach + gap thinning](../../docs/methods/gap-thinning.md)** · 73 observations · **7.127 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/santa-maria-1902-reported.csv) · [Fitting CSV](../../data/inputs/santa-maria-1902-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1abcb56ee72d7f402c838b5911350b4ff17ffb7f/eruptions/santa-maria-1902/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/santa-maria-1902/provenance.json) · [Field audit and sensitivity](../../data/audits/santa-maria-1902/README.md)

[Phase observations](../../data/inputs/santa-maria-1902-phases.csv) · [74 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 32 partial, 42 unknown

The 1 cm contour reaches 429 km WNW. The 128 cm line turns west. The median gives 29 cm at Los Pirineos (≥100), 68 at Helvetia (158) and 14 at Motozintla (40). Both ranges are missed. Quadrant coverage falls to 60.3%. The thin fan crosses unsampled Pacific waters. Omitting the Mexican weather returns reduces the diagnostic integral by 64%. At the 1 mm cutoff the median contains 6.06 km³ versus 8.3 in Williams and Self (1983). Treat the 16.97 km³ power-law extrapolation with caution. **The 1 cm line encloses only 54/73 records.**

![Santa María (Guatemala) at full, proximal and intermediate scales](results/angular-reach+gap-thinning/deposit.png)

The 1 cm outer contour encloses 54 of 73 accepted records. The largest gap between station bearings spans 61.8° clockwise from 67.0°. It accounts for **0.017 km³ (0.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 154 cm 0.325 km from the vent at 280.5° clockwise from north. The nearest accepted site is 0.756 km from this peak. Check the [station predictions](results/angular-reach+gap-thinning/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+gap-thinning/support.json) · [Each contour and its field support](results/angular-reach+gap-thinning/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.110 | 89.9% | 32 | 0.324 |
| Quadrants | 35 | 3.338 | 60.3% | 32 | 1.989 |
| Outer distance band | 17 | 1.581 | 94.1% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+gap-thinning/folds.csv) · [Fit diagnostics](results/angular-reach+gap-thinning/report.json) · [Map checks](results/angular-reach+gap-thinning/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 7.127 | 6.81 | 16.97 | 6.751 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.37 and 12.2 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+gap-thinning/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+gap-thinning/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+gap-thinning/median-grid.npz) · [Reconstruction files](results/angular-reach+gap-thinning/README.md)
