# Novarupta (Katmai)

**Eruption age** 6–8 June 1912 · **Mapped fallout** Primary airfall, Episodes I–III. [Dating reference](https://doi.org/10.3133/pp1791)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 72 observations · **18.48 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/novarupta-1912-airfall-reported.csv) · [Fitting CSV](../../data/inputs/novarupta-1912-airfall-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/novarupta-1912/provenance.json)

[Phase observations](../../data/inputs/novarupta-1912-phases.csv) · [103 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 40 complete, 36 partial, 27 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/novarupta-1912-expanded-reported.csv) · [Fitting CSV](../../data/inputs/novarupta-1912-expanded-fitting.csv) · [Phase assignments](../../data/audits/novarupta-1912/LAYERS.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 78 observations · **18.3 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The 78-site survey adds two Kodiak soil profiles and four Shuyak marsh sections. Ignimbrite eroded B2 at Lower Mageik Creek, so 341 cm is a minimum. The 72-site map and scores below retain the earlier reading.

The three episodes left 37 cm on Kodiak Island, outside the 16 cm contour. Soil sections and offshore cores differ in compaction. A 7 cm bed in a seafloor depression may reflect sediment focusing and remains excluded. The separate phase register adds partial sections with no verified whole-eruption depth. The thin northwestern shoulder contracts. Its reach and the bend west of the vent remain weakly constrained. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Novarupta (Katmai) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 65 of 72 accepted records. The largest gap between station bearings spans 67.5° clockwise from 180.0°. It accounts for **0.32 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.99e+03 cm at the vent. The nearest accepted site is 1.7 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 3 (3) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 60 | 1.557 | 95.0% | 9 | 0.707 |
| Quadrants | 60 | 1.954 | 95.8% | 9 | 0.999 |
| Outer distance band | 17 | 1.597 | 100.0% | 1 | 0.899 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 18.48 | 15.56 | 79.04 | 79.04 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 10.9 and 32.5 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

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

[Observation atlas and site index](observations/README.md) · [Reported CSV](../../data/inputs/novarupta-1912-airfall-reported.csv) · [Fitting CSV](../../data/inputs/novarupta-1912-airfall-fitting.csv) · [Source register](../../data/sources/novarupta-1912/README.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 12.9 and 34.4 km³. Coherent draws give a **conditional 95% interval of 14.2–76.6 km³**. These calculations hold the evidence choices and model fixed. [Hildreth and Fierstein (2012), pp. 87–88](https://doi.org/10.3133/pp1791) report about 17 km³ of bulk fall. Their work shares observations with this reconstruction.

With equal weight per populated geographic block, nominal 95% intervals cover 95.0% of 60 held-out measurements. Their mean negative log score is 1.504. The nine minima score 0.655 as exceedances. The corresponding score for the fitting convention across all evidence is 1.617 with 94.4% coverage among point records.

A separate stress test exposes a weakness near the vent. Withhold sections S5–8 together and all four predictions fall short by more than half. Adding isolated E and H samples as though their depths were usable cumulative endpoints worsens the typical error factor from 4.8 to 16.4. [Compare the inputs and predictions](../../data/audits/novarupta-1912/RESULTS.md).

**What if each ash depth informs only its own layer?** The [three-field study](../../comparisons/phase-fields/novarupta/README.md) added 13 locations in a separate near-vent test. Layer H became easier to predict nearby. Typical error for cumulative depth at 12 sites fell only from a factor of 2.02 to 1.97. Across the four-section gap it rose from 2.92 to 3.09. The [station audit](../../data/audits/novarupta-1912/LAYERS.md) explains why the two Katmai River section numbers remain separate and why the Mount Cerberus column awaits a scale check.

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
