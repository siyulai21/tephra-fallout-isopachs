# Reclús R1 (southern Patagonia, Chile and Argentina)

**Eruption age** ~14.9 cal ka BP · **Mapped fallout** Whole primary R1 fall, including three successive beds at Lago Dorotea. [Dating reference](https://doi.org/10.5027/andgeoV38n1-a06)

## Primary reconstruction

**[Angular Reach + gap thinning](../../docs/methods/gap-thinning.md)** · 30 observations · **16.59 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/reclus-r1-reported.csv) · [Fitting CSV](../../data/inputs/reclus-r1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a1187a5dc632c401d663555e5641e27e019895be/eruptions/reclus-r1/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/reclus-r1/provenance.json) · [Field audit and sensitivity](../../data/audits/reclus-r1/README.md)

[Phase observations](../../data/inputs/reclus-r1-phases.csv) · [30 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 19 complete, 0 partial, 11 unknown

All 30 sites lie southeast, 91 km or more from Reclús. The 1 cm contour encloses them all, with no northern or western field control. The 2 cm contour misses PH, CV1, ES and CM. The 4 cm contour misses PA, PU, POR, ORO and CAB and encloses EO-2 (1–2 cm). The 16 cm contour includes Cerro Castillo (15 cm). The 32 cm contour misses all four thick sites, with modeled medians of 23–26 cm at LD, VB, DL and ESA. The 80 cm peak is extrapolated. About 89% of volume lies outside the site hull and 64% in a 318° sampling gap. The linked transport-trend fit yields 17.61 km³. All six distal readings fall within 95% predictive intervals, but no quadrant can be held out. Shoreline positions, basin focusing and the unsampled tail remain uncertain. **The 318.3° survey gap activates an upwind-thinning prior. Wind direction remains uncertain.**

![Reclús R1 (southern Patagonia, Chile and Argentina) at full, proximal and intermediate scales](results/angular-reach+gap-thinning/deposit.png)

The 1 cm outer contour encloses 30 of 30 accepted records. The largest gap between station bearings spans 318.3° clockwise from 149.5°. It accounts for **10.7 km³ (64.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 79.9 cm 6.56 km from the vent at 129.0° clockwise from north. The nearest accepted site is 85 km from this peak. Check the [station predictions](results/angular-reach+gap-thinning/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+gap-thinning/support.json) · [Each contour and its field support](results/angular-reach+gap-thinning/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 25 | 0.778 | 100.0% | 1 | 1.293 |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 6 | 0.659 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+gap-thinning/folds.csv) · [Fit diagnostics](results/angular-reach+gap-thinning/report.json) · [Map checks](results/angular-reach+gap-thinning/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 16.59 | 14.03 | 49.15 | 13.97 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 8.24 and 38.2 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+gap-thinning/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+gap-thinning/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+gap-thinning/median-grid.npz) · [Reconstruction files](results/angular-reach+gap-thinning/README.md)
