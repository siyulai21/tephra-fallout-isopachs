# Cotopaxi Layer 3 (Ecuador)

**Eruption age** 820 ± 80 yr BP · **Mapped fallout** Entire Layer 3 pumice fall including the upper lithic-rich bed. [Dating reference](https://doi.org/10.1029/2021GC009991)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 18 observations · **0.7185 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cotopaxi-layer-3-reported.csv) · [Fitting CSV](../../data/inputs/cotopaxi-layer-3-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cotopaxi-layer-3/provenance.json) · [Field audit and sensitivity](../../data/audits/cotopaxi-layer-3/README.md)

[Phase observations](../../data/inputs/cotopaxi-layer-3-phases.csv) · [18 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 18 complete, 0 partial

Use the volume provisionally. About 69% lies outside the station hull, 45% beyond 25.2 km and 7% in the empty 287° sector. These areas overlap. The four nested loops extend west. The 16 cm line reaches 45.4 km, enclosing CP023 at 14 cm. That bed falls below its quadrant 95% interval. The 64 cm line misses CP031 at 66 cm. Four readings support 128 cm, though CP001 is smoothed from 179 to 133 cm. No bed constrains the inner 8 km or the eastern flank. Removing the northern 18 cm CP008 reading raises coarse volume by 27%. The 3.57 km³ power-law estimate is dominated by the distal extrapolation. **The 286.6° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Cotopaxi Layer 3 (Ecuador) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 16 cm outer contour encloses 18 of 18 accepted records. The largest gap between station bearings spans 286.6° clockwise from 312.2°. It accounts for **0.0529 km³ (7.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.19e+03 cm at the vent. The nearest accepted site is 8.05 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 0.601 | 100.0% | 0 | — |
| Quadrants | 18 | 1.174 | 95.5% | 0 | — |
| Outer distance band | 5 | 0.363 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.7185 | 0.5943 | 3.574 | 0.5955 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.484 and 1.17 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
