# Mount Spurr, Crater Peak (Alaska)

**Eruption age** 1992 CE · **Mapped fallout** June, August and September primary fallout, partial-section minima. [Dating reference](https://doi.org/10.3133/ofr01370)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 61 observations · **0.6032 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/spurr-1992-sequence-reported.csv) · [Fitting CSV](../../data/inputs/spurr-1992-sequence-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/spurr-1992/provenance.json) · [Field audit and sensitivity](../../data/audits/spurr-1992/README.md)

[Phase observations](../../data/inputs/spurr-1992-phases.csv) · [69 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 69 partial, 0 unknown

All 61 sites give minima. Measured-bed error and coverage are unavailable for the annual deposit. The 16 cm line misses both eastern August minima at A9 and A10. The 4–8 cm contours merge the distinct dispersal axes. The 1 cm contour contracts from 18.9 to 12.7 km due west. The longest radius is still 38.2 km at 346.5°, inside the survey gap. Four qualifying minima fall outside the line. Geographic minimum loss rises from 1.702 to 1.745. The power-law integral diverges on an infinite plane and the Weibull scale is unidentified. The total remains poorly constrained. **The 235.1° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 24/61 records.**

![Mount Spurr, Crater Peak (Alaska) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 24 of 61 accepted records. The largest gap between station bearings spans 235.1° clockwise from 114.2°. It accounts for **0.0637 km³ (10.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 34.8 cm at the vent. The nearest accepted site is 0.663 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 61 | 1.745 |
| Quadrants | 0 | — | — | 61 | 1.172 |
| Outer distance band | 0 | — | — | 16 | 2.206 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.6032 | 0.6212 | 7.578 | 7.578 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.318 and 1.23 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
