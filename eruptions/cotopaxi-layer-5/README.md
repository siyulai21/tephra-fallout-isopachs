# Cotopaxi Layer 5 (Ecuador)

**Eruption age** Slightly younger than 1180 yr BP · **Mapped fallout** Entire Layer 5 black scoria fall. [Dating reference](https://doi.org/10.1029/2021GC009991)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 27 observations · **0.2886 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cotopaxi-layer-5-reported.csv) · [Fitting CSV](../../data/inputs/cotopaxi-layer-5-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cotopaxi-layer-5/provenance.json) · [Field audit and sensitivity](../../data/audits/cotopaxi-layer-5/README.md)

[Phase observations](../../data/inputs/cotopaxi-layer-5-phases.csv) · [27 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 27 complete, 0 partial

Treat the volume as provisional. About 68% lies outside the station hull, 31% beyond the farthest site and 23% in the unsampled 220° sector. These regions overlap. The four nested contours extend west to west-southwest. The 8 cm loop reaches 27.2 km and encloses the 6 cm CP018 bed. The 16 cm line misses CP004, CP014, CP020 and CP027. The 32 cm line falls short of DW13 and CP002. Only CP026 supports 64 cm. The map gives 67 cm there against 115 cm observed. This bed exceeds its geographic 95% interval. Omitting CP026 lowers coarse volume by 22%. Omitting the two farthest western sites raises it by 21%. The survey gives no eastern control. The 1.80 km³ power-law estimate depends on continuation beyond the measured range. **The 220.3° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Cotopaxi Layer 5 (Ecuador) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 8 cm outer contour encloses 27 of 27 accepted records. The largest gap between station bearings spans 220.3° clockwise from 352.9°. It accounts for **0.0657 km³ (22.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 297 cm at the vent. The nearest accepted site is 4.4 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 0.474 | 96.4% | 0 | — |
| Quadrants | 27 | 0.990 | 100.0% | 0 | — |
| Outer distance band | 7 | 0.270 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2886 | 0.2204 | 1.795 | 0.2348 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.196 and 0.451 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
