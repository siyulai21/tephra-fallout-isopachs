# Veiðivötn, 1477 CE

**Eruption age** 1477 CE · **Mapped fallout** Basaltic primary fallout across units. [Dating reference](https://doi.org/10.1007/s00445-026-01966-w)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 43 observations · **7.091 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-reported.csv) · [Fitting CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/veidivotn-1477/provenance.json)

[Phase observations](../../data/inputs/veidivotn-1477-phases.csv) · [43 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 36 complete, 5 partial, 2 unknown

The basaltic fan curves north toward sections with 1 and 2 cm of fallout. One reference point represents a 28 km explosive fissure segment. Discontinuous beds and sparse distal sections limit the thin outer contour. The south and west returns tighten without shortening the northeastern 1 cm tip. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Veiðivötn, 1477 CE at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 41 of 43 accepted records. The largest gap between station bearings spans 138.8° clockwise from 164.9°. It accounts for **0.264 km³ (3.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 2.59e+03 cm at the vent. The nearest accepted site is 5.48 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 21 | 1.834 | 87.5% | 5 | 1.482 |
| Quadrants | 21 | 2.164 | 91.7% | 5 | 2.070 |
| Outer distance band | 8 | 1.360 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 7.091 | 4.361 | 46.79 | 46.79 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 3.96 and 13.6 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The median map gives **7.57 km³ of bulk basaltic fall**. This reconstruction is provisional. It spreads thin ash more widely than the published contours but assigns much less volume to thick fallout. About 45% of the integral lies beyond the farthest field site. Removing just two discontinuous beds increases the area inside 10 cm by 72%. The separate silicic fall, lava and reworked material lie outside this estimate.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 43 | 21 | 5 | 2 | 15 |

Payet–Clerc et al. (2026) describe up to 32 layers near the fissure. Their Table S.1 reports the basaltic deposit by section. We use 35 of those sections, four southern soil profiles, three Askja logs and one northern excavation. Five incomplete sections enter at their reported minima. The survey extends 5.48–278.50 km from the authors’ effective source on the 28 km explosive segment. The [field audit](../../data/audits/veidivotn-1477/README.md) explains why an ambiguous minimum at section 6 stays outside the fit.

[Observation atlas and site index](observations/README.md) · [Reported CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-reported.csv) · [Fitting CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-fitting.csv) · [Table and map checks](../../data/audits/veidivotn-1477/READINGS.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 4.36 and 14.3 km³. Coherent volume draws give a conditional 95% interval of **3.67–56.5 km³**. This range assumes a particular source and interpretation of the beds. Erosion, missing layers and the choice of a single point along the fissure can all affect the field.

The mean geographic negative log score is 2.126. Equal-block 95% coverage is 83.3% for points including minima. On the 21 measurements alone the score is 1.852 and coverage is 84.4%. The intervals miss sections 5 and 10 in separate blocks. With its block held out, section 5 has a predicted bed median of 9.05 cm against a measured 550 cm. The five minima score 1.632 as exceedances.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/heldout.csv.gz) · [Sensitivity and evidence](../../data/audits/veidivotn-1477/RESULTS.md)

## Isopachs at three scales

![Basaltic fall from Veiðivötn across Iceland at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses 41 of 43 records. Only one fitted site shares the 256 cm footprint with the source. The median field cannot reproduce the contrast between 8–12 cm at 29-08-06 and 0.6–1.5 cm at C117, just 2.87 km apart. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/support.json.gz) · [Additional sites and published contour comparison](../../data/audits/veidivotn-1477/comparison.png)

**Geological review. Defer interpreting the affected feature.** The 32–256 cm loops surround the fissure midpoint while the clipped 1–16 cm arcs place southern section 7’s 1–3 cm bed inside 8 cm. The 8–256 cm loops close inside clipped 1–4 cm arcs, with nearly 4 cm mapped at Askja’s 0.7 cm ceiling beside an 8–12 cm bed. The 1–2 cm loops extend offshore northeast, Kvísker’s eastern 10 cm bed lies between 4 and 8 cm and 16–256 cm crowd the vent. Compare the 1–8 cm reach with the existing discontinuous-bed omission and test how the fissure geometry affects the inner loops.

### Direction and field support

The largest gap between station bearings spans 138.8° clockwise from 164.9°. It accounts for **0.318 km³ (4.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 420 km | 54.0° | 0/21 | 0/5 | 0 | 2 |
| 2 | 282 km | 58.5° | 3/17 | 0/5 | 1 | 3 |
| 4 | 163 km | 66.0° | 5/11 | 0/5 | 0 | 2 |
| 8 | 92.9 km | 72.0° | 1/3 | 0/5 | 1 | 2 |
| 16 | 52.8 km | 73.5° | 0/1 | 0/5 | 1 | 0 |
| 32 | 30.9 km | 73.5° | 0/1 | 0/4 | 0 | 0 |
| 64 | 19.8 km | 72.0° | 0/1 | 0/1 | 0 | 0 |
| 128 | 13.2 km | 70.5° | 0/1 | 0/1 | 0 | 0 |
| 256 | 8.97 km | 72.0° | 0/1 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Thickness and area of the basaltic fall with fitted thinning curves](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 7.57 |
| Multi-segment exponential | 4.36 |
| Power law | 46.7 |
| Weibull, scale unidentified | 46.7 |

Sixteen contour ranks from 45.25 to 3.36 cm pass the survey-majority rule. The power-law tail diverges on an infinite plane. Even with an Earth cutoff it contributes 43.9 km³ beyond the last fitted rank. The Weibull fit approaches that same power law with no identified length scale. Treat these as a single extrapolation failure. The [published bulk estimate](https://doi.org/10.1007/s00445-026-01966-w) of 10.8 ± 0.5 km³ uses overlapping evidence and different isopachs. [Selected contours](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/veidivotn-1477/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
