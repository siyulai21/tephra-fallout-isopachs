# Macá MAC1 (Chile)

**Eruption age** 1,440 ± 60 cal yr BP · **Mapped fallout** Entire MAC1 fall from basal dark ash through light pumice, including distal D3. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 13 observations · **2.528 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/maca-mac1-reported.csv) · [Fitting CSV](../../data/inputs/maca-mac1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/maca-mac1/provenance.json) · [Field audit and sensitivity](../../data/audits/maca-mac1/README.md)

[Phase observations](../../data/inputs/maca-mac1-phases.csv) · [13 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 12 complete, 1 partial

Treat the volume as provisional. Geographic 95% coverage is 4/9 and distal coverage is 2/4. Only 9% of the volume lies inside the station hull and 24% lies beyond 125 km. The nearest record, 41 km away, is a conditional fjord ceiling. Omitting it raises coarse volume by 42%. The three nested loops extend east across an unsampled northern flank. The 2 cm line just misses Espejo and encloses two 1 cm beds. The 4 cm line misses Escondida, both 8 cm beds and the El Toro minimum. The 8 cm line stops about 22 km short of Tranquilo even at its longest reach. Lake ages disagree. Substituting the other Esponja core raises coarse volume by 66%. The power law puts 2.26 km³ in the distal tail. **The 300.9° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Macá MAC1 (Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 12 of 13 accepted records. The largest gap between station bearings spans 300.9° clockwise from 154.6°. It accounts for **1.61 km³ (63.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 55.9 cm 5.12 km from the vent at 123.0° clockwise from north. The nearest accepted site is 37 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 2.591 | 44.4% | 1 | 4.303 |
| Quadrants | No eligible split | — | — | — | — |
| Outer distance band | 4 | 2.979 | 50.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 2.528 | 2.299 | 4.138 | 2.312 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.17 and 6.3 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
