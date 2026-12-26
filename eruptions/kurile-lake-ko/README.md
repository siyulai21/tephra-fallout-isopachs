# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Phreatoplinian ash, Plinian fall, co-ignimbrite ash and undifferentiated distal KO. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 45 observations · **71.23 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kurile-lake-ko-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kurile-lake-ko/provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [63 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 59 complete, 4 partial

The estimate is provisional. About 69% of the volume lies outside the station hull and 6.6% beyond the farthest lake. The seven nested contours turn from west near the vent toward NNW over the Sea of Okhotsk. The 64 cm loop misses Ozernaya. At K06 the median is 90 cm against 490–498 cm. Farther out the model gives 24 cm at Mitoga against 10 cm, then misses three 4 cm Chistoe beds and the two thick eastern lake beds. The 1 cm line extends 1,223 km toward the lakes, across a long gap without usable marine thicknesses. Holding out the northwest quadrant covers only 5 of 33 measured beds at 95%. The power law adds 221 km³ beyond the selected contours and diverges on an infinite plane. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 37/45 records.**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 37 of 45 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **5.07 km³ (7.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 132 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 40 | 1.550 | 95.2% | 2 | 1.530 |
| Quadrants | 40 | 2.088 | 78.8% | 2 | 3.039 |
| Outer distance band | 11 | 1.311 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 71.23 | 67.4 | 282.2 | 65.37 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 33.8 and 158 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
