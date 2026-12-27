# Novarupta (Katmai)

**Eruption age** 6–8 June 1912 · **Mapped fallout** Episodes I–III, island ash and Katmai soil profiles. [Dating reference](https://doi.org/10.3133/pp1791)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 91 observations · **28.08 km³ of bulk fallout** includes 17.04 km³ inside the 1.41 cm isopach and 11.04 km³ (39.3%) in the segmented exponential tail. The extended-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 26.53 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 28.08 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/novarupta-1912-fenner-reported.csv) · [Fitting CSV](../../data/inputs/novarupta-1912-fenner-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912) · [Field provenance](../../data/audits/novarupta-1912/fenner-provenance.json) · [Field audit and sensitivity](../../data/audits/novarupta-1912/FENNER.md)

[Phase observations](../../data/inputs/novarupta-1912-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 70 complete, 48 partial

The 2 cm contour encloses 84 of 91 stations. The southeastern lobe extends far beyond marine control. The valley logs cluster northwest of the vent. SHIP19 maps at 90.5 cm against a conditional 157.48 cm minimum. Both Ukak area ranges lie above the local field. **Limited contour support (extended-perimeter).**

![Novarupta (Katmai) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 84 of 91 accepted records. The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.463 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.79e+03 cm at the vent. The nearest accepted site is 1.7 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 67 | 1.549 | 97.2% | 15 | 1.080 | 0.873 |
| Quadrants | 67 | 1.741 | 95.9% | 15 | 1.155 | 1.152 |
| Outer distance band | 22 | 1.289 | 100.0% | 1 | 0.717 | 0.641 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### Joint SPS by phase

The single-field and joint fits use different observation groupings. Add only individual components. Summed maps already include their members.

| Interactive layer | Bulk km³ | Beyond the supported contour |
|---|---:|---:|
| [Named sum + excess](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/Joint) | 29.49 | 44.8% |
| [Named subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/Subtotal) | 1.641 | 63.6% |
| [A](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/A) | 0.4135 | 49.7% |
| [C](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/C) | 0.9954 | 69.5% |
| [E](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/E) | 0.1294 | 58.9% |
| [H](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/H) | 0.1026 | 67.4% |
| [Unassigned excess](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912/Unassigned) | 27.85 | 43.7% |

All 70 complete sections constrained unassigned fallout. 67 supplied positive differences for the initial shape. The fit adjusted the initial footprint. Fenner’s letters describe local beds with uncertain regional ties. The mapped A, C, E and H beds cover only part of Episodes I–III. Much of the volume remains unassigned, including possible fine fallout from pyroclastic currents.

The soft volume range is 14.04–56.17 km³, based on the published single field (28.08 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 61 / 61 | 0.961 | 0.958 |
| Outer quarter | 26 / 26 | 1.495 | 0.913 |

Mean absolute log errors use matched withheld sections and refitted controls. These exploratory scores cannot validate the individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 48.24 | 27.51 | 160.5 | 160.5 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 20.9 and 133 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The median map gives a provisional **20.5 km³ of bulk fallout**. About 6 km³ lies beyond 500 km. A single 7 cm bed in a seafloor depression would raise the estimate to 24.9 km³ if all that ash had fallen directly there. We exclude it pending evidence on sediment focusing.

**The map puts 32.3% of its volume in beds thinner than 1 cm.** Adding the four published layers on the same bulk basis would give at most about 10.5% from their reported volumes. Even inside the radius of the farthest site the map assigns more to thin beds than those curves allow worldwide. The [comparison of estimates](../../comparisons/novarupta-1912/README.md) accounts for overlap, rounding and survey omissions. Both estimates depend on how far the ash extended offshore.

## Principal thickness dataset

| Accepted sites | Measurements | Minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 72 | 60 | 9 | 0 | 3 |

We combine all three explosive episodes and delayed settling, excluding ignimbrite, surges, collapse mud and later transport. At each exposure we sum the distinct preserved fall beds once. Some sections end within the deposit. We use those minima at their reported depths. A sample deliberately cut from one thin ash horizon has a different meaning. [See the logs and picked boundaries](../../data/audits/novarupta-1912/PLATE.md) and the [station decisions](../../data/audits/novarupta-1912/README.md).

The survey joins 55 land locations, including 17 soil profiles, to 12 shelf cores and five Gulf of Alaska stations. Fresh estimates, compacted soil horizons and seabed deposits retain differences in preservation. Primary origin, location and the completeness of some published totals remain uncertain. At [Hidden Harbor](../../data/audits/novarupta-1912/README.md#the-printed-stations) the printed 26 cm could represent only the upper fall package.

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912) · [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/novarupta-1912-airfall-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/novarupta-1912-airfall-fitting.csv) · [Source register](../../data/sources/novarupta-1912/README.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 12.9 and 34.4 km³. Coherent draws give a **conditional 95% interval of 14.2–76.6 km³**. These calculations hold the evidence choices and model fixed. [Hildreth and Fierstein (2012), pp. 87–88](https://doi.org/10.3133/pp1791) report about 17 km³ of bulk fall. Their work shares observations with this reconstruction.

With equal weight per populated geographic block, nominal 95% intervals cover 95.0% of 60 held-out measurements. Their mean negative log score is 1.504. The nine minima score 0.655 as exceedances. The corresponding score for the fitting convention across all evidence is 1.617 with 94.4% coverage among point records.

A separate stress test exposes a weakness near the vent. Withhold sections S5–8 together and all four predictions fall short by more than half. Adding isolated E and H samples as though their depths were usable cumulative endpoints worsens the typical error factor from 4.8 to 16.4. [Compare the inputs and predictions](../../data/audits/novarupta-1912/RESULTS.md).

**What if each ash depth informs only its own layer?** The [three-field study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/novarupta/README.md) added 13 locations in a separate near-vent test. Layer H became easier to predict nearby. Typical error for cumulative depth at 12 sites fell only from a factor of 2.02 to 1.97. Across the four-section gap it rose from 2.92 to 3.09. The [station audit](../../data/audits/novarupta-1912/LAYERS.md) explains why the two Katmai River section numbers remain separate and why the Mount Cerberus column awaits a scale check.

![How the same observations affect near-vent prediction and volume by distance](../../data/audits/novarupta-1912/comparison.png)

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/heldout.csv.gz)

**How far can the map predict?** When we withheld the farthest 18 sites, the median map underestimated 16 of 17 measured beds. Applying the training map’s last exponential slope at the same area ranks increased all 17 errors. Both missed the Seldovia minimum. [Compare the same beds under two sampling patterns](../../comparisons/distal-tails/README.md#novarupta-at-the-same-17-beds). Only the approximate Katalla depth was below 1 cm. Those sites cannot settle how much thin ash fell offshore.

## Isopachs at three scales

![Median Novarupta fallout thickness from the dome to the Gulf of Alaska](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/deposit.png)

The 2 cm contour encloses 65 of 72 records. The 1,024 cm contour surrounds the vent and two records. Thinner distal fallout contributes to the integral. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/support.json.gz) · [Grid and volume checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/README.md)

**Geological review. Defer interpreting the affected feature.** The unlabeled 1,024 cm core contains two minima, the 64 cm line encloses a 19 cm northeastern bed and the 4–128 cm arcs run off the panel. The 128–1,024 cm lines crowd the vent, while the 2–64 cm fan leaves the 74 cm Kukak Bay bed east of even the 32 cm contour. The 16 cm loop misses thick Kodiak sections and the 2–4 cm arcs bulge southeast, with part of the 2 cm line about 210 km from any station. Check the Kodiak and offshore sections separately along the southeast axis, distinguishing the three eastern 2 cm Gulf beds from the unsampled southern arc.

### Direction and field support

The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.348 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 471 km | 106.5° | 2/54 | 0/7 | 1 | 0 |
| 4 | 323 km | 106.5° | 1/45 | 0/7 | 4 | 0 |
| 8 | 194 km | 108.0° | 3/40 | 0/7 | 6 | 0 |
| 16 | 107 km | 108.0° | 14/31 | 0/7 | 2 | 1 |
| 32 | 63.4 km | 109.5° | 4/9 | 0/6 | 4 | 0 |
| 64 | 39.4 km | 111.0° | 3/7 | 0/6 | 1 | 0 |
| 128 | 25.8 km | 112.5° | 1/4 | 0/4 | 0 | 0 |
| 256 | 17.3 km | 112.5° | 0/3 | 0/2 | 0 | 0 |
| 512 | 11.4 km | 112.5° | 0/1 | 0/2 | 0 | 0 |
| 1024 | 6.94 km | 112.5° | — | 0/1 | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![The segmented exponential thins faster than the power law beyond the fitted ranks](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

The multi-segment exponential gives 16.25 km³. It keeps the mapped deposit through 2 cm. Of the 4.28 km³ difference from the direct estimate, 3.89 km³ comes from beds thinner than 1 cm. [Compare the two tails](../../comparisons/novarupta-1912/EXPONENTIAL.md) at 1 cm, 1 mm and 0.1 mm. Even the exponential leaves more thin fallout than the four published layer curves allow on a common basis.

The power law and Weibull both give 82.55 km³ on the finite Earth. The Weibull scale is unidentified. Both tails diverge on an infinite plane and contribute 70.76 km³ each on the finite domain. Treat them as one warning about extrapolation. [Contour tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Calculation record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
