# Firiplaka tephra (Milos, Greece)

**Eruption age** c. 37 ka · **Mapped fallout** Undivided primary fallout of the CA7 eruption in the Aegean Sea. [Dating reference](https://doi.org/10.1029/2021GC010011)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 14 observations · **2.102 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/milos-firiplaka-reported.csv) · [Fitting CSV](../../data/inputs/milos-firiplaka-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e8bd4feb415784e8ed9f9198f9ba09b2e11af1f5/eruptions/milos-firiplaka/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/milos-firiplaka/provenance.json) · [Field audit and sensitivity](../../data/audits/milos-firiplaka/README.md)

[Phase observations](../../data/inputs/milos-firiplaka-phases.csv) · [14 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 10 complete, 1 partial, 3 unknown

The linked transport-trend fit gives 2.845 km³. Both 1 cm outlines miss the 1 cm beds at 40 and 41. Flank thinning shortens the southern 1 cm radius from 89 to 70 km. The northern extension is untested. About 75% of the catalogue integral lies outside the core hull and 25% beyond the farthest core. At intermediate range the 4 cm line misses the 6 cm bed at 35. The proximal 8 cm line misses 9 cm at 56 and contains only core 7, where the median gives 11.8 cm against 22 cm measured. At the catcher the median of 5.8 cm clears the 5 cm minimum. The Trident tie is tentative and the vent is a proxy. The outer 95% intervals cover all four measured beds. This is a small test. The 15.46 km³ power-law result depends on a long tail beyond the sampled area. **The 214.2° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 10/14 records.**

![Firiplaka tephra (Milos, Greece) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 10 of 14 accepted records. The largest gap between station bearings spans 214.2° clockwise from 224.3°. It accounts for **0.846 km³ (40.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 16.3 cm 3.71 km from the vent at 108.0° clockwise from north. The nearest accepted site is 10.3 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 13 | 1.370 | 100.0% | 1 | 0.394 |
| Quadrants | 13 | 1.400 | 100.0% | 1 | 0.601 |
| Outer distance band | 4 | 1.377 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 2.102 | 1.809 | 15.46 | 1.734 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.15 and 4.06 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
