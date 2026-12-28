# El Reventador (Ecuador)

**Eruption age** 3 November 2002 · **Mapped fallout** Ash fall observed 3–6 November, mixed compaction. [Dating reference](https://doi.org/10.1016/j.jsames.2026.105997)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002/Single) · **0.1139 km³** · 66 sections, including 22 complete logs and 44 lower bounds. The segmented exponential beyond 1.19 cm contributes 41.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

2 sections supply no usable sequence bound.

The outer contour encloses 59 of 66 sections.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 22 / 22 | 0.343 | 0.348 |
| Spatial blocks · minimum | 44 / 44 | 0.158 | 0.159 |
| Outer quarter · minimum | 15 / 15 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002/Survey) · Ash fall observed 3–6 November, mixed compaction

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 68 observations · **0.08759 km³ of bulk fallout** includes 0.08337 km³ inside the 0.0526 cm isopach and 0.004215 km³ (4.8%) in the segmented exponential tail. The extended-perimeter screen retains 23 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.08715 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.08759 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/reventador-2002-survey-reported.csv) · [Fitting CSV](../../data/inputs/reventador-2002-survey-observations.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002) · [Field provenance](../../data/audits/reventador-2002/provenance.json)

[Phase observations](../../data/inputs/reventador-2002-phases.csv) · [68 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 22 complete, 46 partial

The westward oval has a tightly rounded eastern end. The middle of the lobe is sparsely sampled between the vent and the distant transects. Only two sites enter the proximal view. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 41/68 records.**

![El Reventador (Ecuador) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 41 of 68 accepted records. The largest gap between station bearings spans 209.5° clockwise from 284.1°. It accounts for **0.0102 km³ (11.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 6.36 cm at the vent. The nearest accepted site is 7.76 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 65 | 0.674 | 96.9% | 0 | — | 0.381 |
| Quadrants | 65 | 1.428 | 100.0% | 0 | — | 0.897 |
| Outer distance band | 14 | 1.626 | 85.7% | 0 | — | 0.839 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.09369 | 0.08783 | 0.0893 | 0.08695 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.049 and 0.235 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The median map gives a provisional **0.0844 km³ of bulk fallout**. About 71% of it lies within 50 km of the crater. Just three readings come from that region, all early reports from outside the main field team. The map estimates a mixed set of rain-compacted and loose deposits. The eastern cloud and the accumulation after each visit remain poorly known.

## Principal thickness dataset

| Accepted sites | Measurements | Minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 68 | 65 | 0 | 2 | 1 |

We use the mean layer depth at each visit and a 3–5 mm report from the old Quito airport. The two limits are <0.5 mm. The authors' loose and rain-compacted estimates describe alternative states of the same ash. Repeated samples from Quito cannot be summed. The 2002 paroxysm opened a much longer period of activity. This case excludes pyroclastic currents and subsequent eruptions.

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#reventador-2002) · [Reported and fitting CSV](../../data/inputs/reventador-2002-survey-observations.csv) · [Field audit](../../data/audits/reventador-2002/README.md) · [Source and credits](../../data/sources/reventador-2002/README.md)

## Volumes and geographic prediction

The pointwise lower and upper quartile maps integrate to **0.0451 and 0.329 km³**. Coherent deposit draws give a conditional 95% interval of **0.0432–1.18 km³**. Numerical checks passed. These calculations condition on the selected observations and model. They cannot establish how much the unmeasured eastern plume deposited.

On 67 common survey sites the median map gives **0.0804 km³ as observed, 0.0875 km³ loose and 0.0452 km³ rain compacted**. The paper uses rain-compacted contours and adds a separate allowance for missing material. Its final 0.080 km³ and our field-based 0.0844 km³ describe different quantities. [Compare compaction, site selection and extrapolation](../../data/audits/reventador-2002/RESULTS.md).

Only three early reports constrain the inner 50 km. Omitting the nearest (S2, 4 mm at 7.76 km) raises median volume from **0.0844 to 0.150 km³**. This sensitivity matters more than the 5.3% reduction from switching to an exponential tail. The original timing and a second section near S2 would help most.

[![Volume sensitivity, rain-compacted contour areas and the 14 outer measurement predictions](../../data/audits/reventador-2002/comparison.png)](../../data/audits/reventador-2002/RESULTS.md)

The equal-block geographic negative log score is 0.926. The 95% predictive intervals cover 89.2% of measured beds on average across blocks. When all 17 outer sites are withheld together, the median prediction exceeds every one of the 14 measured beds there. In an exploratory test the exponential continuation reduces error at six beds. All 14 remain too thick. Site spacing and the change from early to rain-affected readings may contribute.

[Volume and validation table](results/wrapped-volumes.csv) · [Diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![The supported 1 cm outline extends west of El Reventador](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/deposit.png)

Only the 1 cm level meets the display rules. It encloses the vent and **17 of 68 sites**, below the 90% target at the minimum level. The observation atlas above includes the thin sites beyond these frames at finer relief resolution. The bulk integral includes the thinner beds, which contribute 30.2% of the median estimate. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/support.json.gz) · [Grid and integration](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The sole 1 cm arc turns east of the vent and exits west and south, with only the 0.4 cm S2 reading to constrain its southeast side. Both 1 cm branches leave the western edge across an unsampled sector, and the two visible stations constrain only the southern and eastern sides. The 1 cm outline closes 66 km west and excludes 11 of 28 measurements of at least 1 cm, including western groups S31–34 and S39–43. Check S2 timing and compaction against the western groups and seek an independent section in the first 40 km west of the crater.

### Direction and field support

The largest gap between station bearings spans 209.5° clockwise from 284.1°. It accounts for **0.0103 km³ (12.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.1 km | 262.5° | 11/28 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Area ranks and four bulk volume estimates for the preserved ash](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

The segmented exponential gives **0.0799 km³**, 5.3% below direct integration. Both use the same 0.0698 km³ core down to 3.54 mm. Beyond that contour the direct field contributes 0.0145 km³ and the exponential 0.0100 km³. The power law gives 0.109 km³ in total and the Weibull 0.0814 km³. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Alternative estimates](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [All results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/README.md)
