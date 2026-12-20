# Cross-eruption results

Browse the fitted isopachs together or open a case for its observations, geological interpretation and thickness–area plot. [Isopach atlas (PDF)](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-vesuvius-1631/three-scale-atlas.pdf) · [Eruption catalogue](../eruptions/README.md)

[Geological review at all three scales](../eruptions/README.md) pairs each plate with geographic predictions. [Vesuvius 1631](../eruptions/vesuvius-1631/README.md#direction-and-field-support) shows why a high coverage score can coexist with a poorly supported dispersal direction.

[Wrapped versus advective settling](#wrapped-versus-advective-settling) compares two families on identical holdouts and checks their contour geometry for every eruption.

## Catalogue results

Across **37 eruptions and 4,583 accepted observations**, the geographic tests include 3,264 records scored as measurements and 718 reported minima. Of the records scored as measurements, 26 come from surveys awaiting a source audit. For the measurement group, the mean negative log score is 1.369 and nominal 95% intervals cover 91.3%. Each populated fold and then each eruption receives equal weight. Minima are scored separately as exceedances. 36 of 37 fits pass their map-integration, volume-draw and geographic-fold checks. [Volume and validation table](principal-volumes.csv)

**[Enco’s conditional interval](../eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) is unstable.** Its upper endpoint changed by 26.2% on the last refinement. The largest difference between the two integration rules for individual draws was 1.84%. The separate integrals of the pointwise median and quartile maps passed. When comparing cases, use the mapped component named on each page. Several reconstructions cover only a single fall bed.

[Geographic coverage](coverage.md) distinguishes 95% intervals evaluated on records scored as measurements from those evaluated at every fitted point. Equal block and equal row weights put the measured result on opposite sides of 95% in three of the 37 surveys.

[Survey extent](survey-extent.md) partitions each median-map volume by the convex hull and the distance to the farthest observation. The [thin fallout comparison](survey-extent.md#is-thin-fallout-always-far-away) splits the material in beds below 1 cm across the same regions. An [exponential continuation](novarupta-1912/EXPONENTIAL.md) gives less thin fallout in 33 of 34 comparable targets. The hull can span large gaps. Geographic holdouts test prediction away from the training sites.

A [test at distant stations](distal-tails/README.md) keeps the map’s spatial ordering and changes its outer thinning curve. On the 33 surveys with both forecasts, direct map predictions were closer to measured beds in 22, the exponential in three and the difference was small in eight. The stations alone cannot establish the better volume estimate.

The [La Palma study](../eruptions/tajogaite-2021/README.md) illustrates why local bed predictions and whole-Earth volume need separate evaluation. Geographic intervals cover 260 of 262 measurements. The primary median still falls below all 14 readings within 1 km and assigns 86.5% of the integrated volume to the region beyond the farthest fitted site. At [Calbuco](../eruptions/calbuco-2015/README.md) three points remain for training when the main lobe is withheld.

## Reading published contour areas

At [Veiðivötn](../data/audits/veidivotn-1477/RESULTS.md) the reconstructed area at 1 cm exceeds the published area by a third. At 10 cm it falls to less than a third of the published area. Integrating just the thickness increments between 2 and 1,000 cm gives 2.36 km³, below the 3.88 km³ minimum implied by the published contours. This comparison needs no extrapolation beyond these contour levels.

The [January 2020 Taal comparison](taal-2020/README.md) checks a published map against its fitted curve. The outer contour encloses about 8,600 km², close to the sum of seven entries. The plot uses the last entry alone, about 3,865 km². See how that choice and the thickness assumed inside the first contour affect three volume estimates. Taal remains outside the fitted catalogue.

## Where predictions fail

These investigations keep the [29-eruption edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) fixed so changes to the catalogue do not change the comparisons.

- **A missing layer matters differently at each end of a sequence.** At [37 complete Pollena sections](wrapped-angular-covariance/enco-pollena-components/README.md), the median sum is 1.15 times the main bed but 7.5 times the late ash. Hiding one or the other changes which rule best predicts the sum. Loss of material at genuinely incomplete sections may follow another process.
- **A derivative at the vent can mislead.** In all 29 [historical regional fields](wrapped-angular-covariance/enco-vent/README.md), the limiting probability of some increase among 16 rays exceeds 55.8%. At Askja the same event at 100 m has probability below 5 × 10⁻²³. Only one survey has an observation within 1 km. [Adjacent bearings](wrapped-angular-covariance/enco-vent-pairs/README.md) resolve 28 of 32 formerly ambiguous comparisons at probability one half. Four remain open.
- **The visible layer and the scoring population both matter.** A [complementary layer model](wrapped-angular-covariance/enco-pollena-fractions/README.md) improved total-thickness forecasts over a threshold rule in all 12 main-layer comparisons at Pollena. For late ash with minima in training, giving eight nearby profiles one group weight reversed all six comparisons.
- **Survey geometry limits precision.** Across those 29 surveys, the median of the within-survey lower limits on the [95% interval factor](wrapped-angular-covariance/enco-precision/README.md) under each stored model is 3.18 at recorded sites and 14.65 at the vent. A large ratio can arise even when both endpoints describe negligible thickness.
- **Individual probabilities can conceal dependence.** At three historical surveys the [direct two-site check](wrapped-angular-covariance/enco-joint/README.md) bounds changes in 210 joint exceedance probabilities below 0.15070 percentage points. This compares a stored field with the full posterior under the same model.
- **The ranking depends on what is left out and how it is scored.** In the original 29 surveys the wrapped bed forecasts beat geometric inverse-distance weighting on 24 geographic tests. The geometric control has smaller average error when quadrants are held out. The arithmetic ranking on those quadrants [reverses when beds receive equal weight](wrapped-angular-covariance/idw-control/balance/README.md). [Paired predictions and local controls](wrapped-angular-covariance/idw-control/README.md) include separate results for revised Mount St. Helens, Calbuco and La Palma.
- **Distal beds were often thicker than predicted.** At 267 measurements beyond every training radius, nominal 95% intervals covered 77.9%. Inside the training hull they covered 93.8%. Three eruptions account for 40 of the 55 distant observations above their upper limit. [Distances, coverage and influence checks](wrapped-angular-covariance/calibration/extrapolation/README.md)
- **The test design affects what a score means.** The [same 696 outer beds](wrapped-angular-covariance/calibration/field/README.md) can have nearer neighbours after an entire outer band is withheld than after geographic blocks are withheld. Reweighting [shared survey locations](wrapped-angular-covariance/calibration/overlap/README.md) changes the sign of some average log-score differences.
- **Stable numerical estimates can be physically implausible.** The [volume-tail audit](wrapped-angular-covariance/enco-tail/README.md) finds impossible deposits in Enco simulations. A [continuous-area calculation](wrapped-angular-covariance/continuous-volume/README.md) also finds an Earth-volume exceedance probability of at least 0.241% at Enco and 1.39 per million at Pollena. The problem persists in both cases before model components are discarded.
- **Transport can dominate the far tail.** At Enco the [continuous interpolation bounds](wrapped-angular-covariance/enco-interpolation/README.md) separate all three treatments at one million km³. [Adding volume over disjoint sectors](wrapped-angular-covariance/enco-sector-sums/README.md) also separates them at 10,000 km³. At 100 km³ the original model has at least 1.1197 times the probability under tapered advection. How either alternative compares with 2.5% at 100 km³ remains open.
- **The historical Enco 95th percentiles straddle 100 km³.** The [original model](wrapped-angular-covariance/enco-convex-volume/README.md) puts over 5% of its probability above this threshold and the planar-normalized model under 4.24%. Even the [closest pairing of predictions](wrapped-angular-covariance/enco-convex-volume/COUPLINGS.md) leaves at least 0.86519% differing by a factor over 100 in that direction.
- **The original Enco model’s 97.5th percentile lies between 100 and 10,000 km³.** [Two numerical bounds](wrapped-angular-covariance/enco-projection/README.md) settle the upper comparison. Returning [any three individual bounds](wrapped-angular-covariance/enco-projection/ROBUSTNESS.md) to their previous values retains the decision. The probability of impossibly large volumes remains material.
- **The first screen can miss correlated evidence.** In [eight checks on four surveys](wrapped-angular-covariance/calibration/screen/README.md), the joint probability discarded stayed below ten parts per million. In one synthetic test with 32 limits at a single site, the same rule discarded 61%. The usual diagnostic measures the product of marginal probabilities.
- **Giving volume its own prior reduces the probability of impossible extremes at Enco.** In an [independent-volume experiment](wrapped-angular-covariance/volume-prior/README.md), six variants put at most 0.132% above Earth volume at Enco, below the original 0.241% floor. The upper percentiles varied too much across streams in 25 of 27 pilot comparisons and seven [replications](wrapped-angular-covariance/volume-prior/replication/README.md). With the original shape and independent reference volume, the estimate at 100 km³ is still unresolved.
- **A detection limit does not erase the value of distant stations.** In [three paired synthetic surveys](wrapped-angular-covariance/volume-prior/diffuse/reporting/README.md) adding two outer rings reduced the probability of missing a broad lobe by 34.89–41.33 percentage points with the independent reference volume prior. That result assumes every reading below 2 mm was reported as an upper limit.
- **Changes in means can greatly exceed changes in probability.** At Huilo [planar normalization](wrapped-angular-covariance/enco-overlap/README.md) divides the mean volume by over 1,421 while changing the probability of any common event by less than 0.975 percentage points. [Attainable changes](wrapped-angular-covariance/enco-residual/README.md) show why probability limits alone can leave the upper tail open. [Conditional means](wrapped-angular-covariance/enco-moment-transfer/README.md) narrow Enco’s original probability of exceeding 10,000 km³ to 1.991%–3.595%, still spanning 2.5%.
- **Selection alone changes Huilo’s expected volume.** With the same observation law, [the mean under all component labels](wrapped-angular-covariance/enco-huilo/README.md) exceeds 26,121 km³. Restricting to labels occupied by the archived draws gives less than 19.96 km³. The [full model’s 99th percentile](wrapped-angular-covariance/enco-convex-events/README.md) is at most 100 km³. Fields above one million km³ contribute more than 99% of the mean at Huilo. At Satsuma the selection comparison remains open. These calculations diagnose the model’s behaviour.
- **Low probability can have a large effect on the expectation.** At [Pirehueico](wrapped-angular-covariance/enco-tilt/pirehueico.md), the two selection steps discard about 0.00685% of the posterior probability. Those components alone contribute at least 175,900 km³ to the model's expected volume, an extreme extrapolation in directions far from the surveyed sites.
- **Extreme volumes are possible before fitting.** In the historical 29 survey geometries the [original transport prior](wrapped-angular-covariance/enco-radial-prior/README.md) assigns at least 1/192 probability to a volume larger than Earth. Reducing the variation around that transport trend in the tested ways leaves the bound intact.
- **Expected volumes and upper percentiles tell different stories.** For the full conditional distributions at [Enco and Pirehueico](wrapped-angular-covariance/enco-tilt/README.md) and [Pollena](wrapped-angular-covariance/enco-pollena/README.md), the original model has the largest expected volume, followed by planar normalization and then tapered advection. Rare enormous predictions can dominate these means. [Tighter probability bounds](wrapped-angular-covariance/enco-rearrangement/README.md) still leave open whether either revision puts Enco’s 97.5th percentile below 100 km³.
- **The high end of the volume range is sensitive to simulation.** In the [31-survey replay](wrapped-angular-covariance/calibration/monte-carlo/README.md#replay-of-the-31-survey-catalogue), all saved samples reproduced their reported quantiles. Fresh draws from the stored posteriors changed two endpoint orderings within overlapping numerical ranges. Keep the [29-survey historical comparison](wrapped-angular-covariance/calibration/monte-carlo/README.md) separate.
- **Small contour differences need a resolution check.** On analytic footprints, [equal rotations](wrapped-angular-covariance/calibration/resolution/README.md) give unequal computed overlap on sparse grids. The follow-up compares alternative grids with predeclared criteria on separate shapes.

## How to read the scores

The original packet columns `geographic_negative_log_score` and `geographic_point_coverage95` retain the fitting convention, including minima as points. The `geographic_measured_*` columns use records classified as point measurements, including some thicknesses derived from mass loading. The `geographic_minimum_*` columns evaluate reported minima as one-sided evidence. Scores for point densities and probabilities of bounds are on different scales. An empty score means that the survey contains no records in that group. [Validation by field evidence](field-validation.csv) · [Scoring rules](../docs/methods/reported-minimum-fitting.md#holdout-reporting-by-field-evidence)

The isopach atlas gives the count of records inside the outer contour and identifies cases where the 1 cm floor encloses fewer than 90%. Thickness–area extrapolations can assign substantial volume beyond the observed range. In the published synthetic tests, the conditional intervals contain 9 of 14 known volumes. [Map conventions](../docs/OUTPUTS.md) · [Volume calculation](../docs/methods/wrapped-volume.md) · [Known-volume tests](wrapped-angular-covariance/known-volume.csv)

### Does one eruption change the comparison?

**Omitting Pinatubo now reverses only the upper-limit result.** Compare both forecasts on the same 1,159 outer observations. Positive differences in mean negative log score favour geographic blocks.

| Field evidence | Targets | Eruptions | Distal minus geographic (nats) | Without Pinatubo |
| --- | ---: | ---: | ---: | ---: |
| Measured bed | 870 | 37 | +0.10968 | +0.06535 |
| Reported minimum | 64 | 15 | +0.17618 | +0.05273 |
| Upper limit | 109 | 16 | −0.01242 | +0.05541 |
| Interval | 116 | 22 | +0.31752 | +0.05530 |

In the [35-eruption comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/af441e4d30356151e8cd0dca38bda3932d498dd0/comparisons/README.md#does-one-eruption-change-the-comparison), measured beds gave +0.03754 overall and −0.01026 without Pinatubo. [El Reventador](../data/audits/reventador-2002/RESULTS.md) adds just 14 measured outer beds. All score worse in the distal test. Their combined difference of 61.85 nats accounts for 65% of the current net gap. Giving each eruption equal weight yields +0.13890. Weighting the 94 nonempty combinations of eruption and both test folds equally gives +0.06046.

Omitting Aira alone also reverses the upper-limit result. No other single omission reverses a sign. The 11 minima from [Vesuvius 1631](../eruptions/vesuvius-1631/README.md) average +0.31205. They change the minimum score difference without Pinatubo from −0.00432 to +0.05273.

Holding out an angular quadrant scores **0.42356 nats worse** than geographic blocks on 3,142 shared measured beds. That sign survives every single-eruption omission. On the 503 targets where the quadrant fit retained more training records, its score is 0.12797 nats better. These designs change which sites can inform predictions. They cannot isolate a distance effect or establish volume accuracy.

[Reproduce the comparison and test the effect of uncertain depths](../docs/methods/target-robustness.md#compare-holdouts-on-the-same-field-rows)

## Proximal direction

The [matched comparison on 17 eruptions](wrapped-angular-covariance/local-direction/README.md) shows where a dense inner survey resolves a local direction. It includes the 12–14 cm Pinatubo contours, the Minoan inner sector tests, the 23 new An-ei localities and the checks on the distal volume tail.

## Field evidence and sensitivity

[Aniakchak’s opening fall](../data/audits/aniakchak-1931/reconstruction/README.md) shows how a few near-source measurements affect distant extrapolation. Removing six incomplete sections raises the median-map integral by 94%. About 70% of the increase lies beyond the farthest original station. The [ash assignments](../data/audits/aniakchak-1931/ash/FIELD.md) also affect the main bearing.

[When do separate phases constrain the whole deposit?](phase-fields/README.md) A synthetic comparison with known thinning shapes shows how a second phase reading can fix total volume, and how a wrong label can still fit every reading. The [field proposal](phase-fields/FIELD.md) distinguishes this example from predictions for real eruptions.

| Eruption | What the study tests |
|---|---|
| Novarupta | [Layer and marine tests](../data/audits/novarupta-1912/RESULTS.md) show a near-vent prediction failure. The [published layers](novarupta-1912/README.md) allow at most about 10.5% of the volume in beds below 1 cm on a common basis. The map gives 32.3%, with a discrepancy even inside the farthest site radius. |
| Aira and Shikotsu | How alternative field readings, distal cores and geographic coverage affect their respective fits. [Aira field decisions](../eruptions/aira-osumi/README.md#sensitivity-to-field-decisions) · [Shikotsu field decisions](../eruptions/shikotsu-1/README.md#sensitivity-to-field-decisions) |
| Aso-4 | Moving Hole 795A to its archived position and withholding the Shatsky or northern Okinawa Trough bed. [Core positions and omission tests](wrapped-angular-covariance/aso-occurrences/README.md) |
| Tōya and Aso-4 | How a continuous bed, a patch-bearing sample, a peat-hosted ceiling and two independent beds change local thickness and contour reach. [Five core records and matched refits](wrapped-angular-covariance/core-reinspection/README.md) |
| Fuji Hōei 1707 | [Matched predictions](../data/audits/fuji-hoei-revision/opening-study/README.md) separate the source revision from moving the vent. In the [93-site version](../data/audits/fuji-hoei-revision/opening-profiles/README.md), 58% of the median-map volume lies closer than the nearest opening-bed station. |
| Campanian Ignimbrite | How Mediterranean core correlations, eastern field evidence and weaker site bounds affect the 220-observation fit. [Occurrence review](wrapped-angular-covariance/campanian-occurrences/README.md) |
| Minoan | The influence of the near-vent survey, disputed marine readings and site-specific bounds. [Field-interpretation study](wrapped-angular-covariance/minoan-occurrences/README.md) |

### Earlier Campanian editions

The 201-observation Black Sea study tests the BSC_721 bed and the ceiling at 24-GC3. The 200-observation northern-flank study varies six archive bounds. An earlier Adriatic study tests a central core, and the transport study compares two continuations across thirteen surveys. Each study retains its matched inputs and predictions. [Black Sea](wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern bounds](wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Adriatic constraint](wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Transport comparison](wrapped-angular-covariance/campanian-flank/README.md)

Earlier catalogue editions remain available at their publication revisions. [Thirteen-eruption release](https://github.com/siyulai21/tephra-fallout-isopachs/blob/cab7c540/comparisons/README.md) · [Source-separated catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions) · [Wrapped development revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7708ecae30f743a011a2cf5d2050f4c16df753eb)

## Wrapped versus advective settling

**Keep wrapped as the default. Reject the single plume for reconstruction.** In this [frozen development comparison](../src/empirical_isopach/models/README.md#frozen-comparison-for-directive-268), the plume lost on measured geographic prediction in 34 of 37 eruptions. It also failed geological review. Neither model resolves the unsupported southern extension at Vesuvius. No published inputs, contours or volumes change.

[All paired folds](model-holdouts.csv) · [Reproduce scores and maps](../src/empirical_isopach/models/README.md#run-a-comparison) · [Input editions](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a3471f13/data)

Both models were trained afresh on the same buffered complements of 4,583 records. All 312 pairs matched the archived split IDs. The 10,202 test predictions per model reuse observations across designs. Average within each fold, then over eligible folds within each eruption, then equally across eruptions. The first four scores are negative log predictive densities in natural-log cm or negative log event probabilities, lower is better. Coverage refers only to measurements. Fit minima at threshold and score withheld minima as exceedances.

| Holdout | Model | Measured | Minimum | Upper | Range | 50% coverage | 95% coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic | Wrapped | 1.369 | 1.672 | 0.919 | 2.785 | 50.5% | 91.3% |
| Geographic | Plume | 1.999 | 2.304 | 0.825 | 4.285 | 37.5% | 79.4% |
| Quadrants | Wrapped | 1.835 | 1.421 | 0.648 | 2.903 | 43.4% | 89.0% |
| Quadrants | Plume | 2.387 | 1.778 | 1.217 | 4.373 | 29.9% | 75.3% |
| Distal | Wrapped | 1.742 | 2.325 | 0.690 | 2.566 | 45.2% | 84.7% |
| Distal | Plume | 2.275 | 2.440 | 0.350 | 3.377 | 32.2% | 80.5% |

Of 148 geographic, 127 quadrant and 37 distal folds, six quadrant folds have no measurements. Hudson has no usable quadrant split. Eligible eruption counts in score-column order are 37/30/21/28, 36/30/21/27 and 37/15/16/22. The median paired geographic loss increase was 0.404. The plume improved at Mount St. Helens (−0.518), YTT (−0.281) and barely at Taupō (−0.004). Upper-limit scores improved in two designs. The plume won 10/36 quadrant and 9/37 distal measured comparisons.

All 306 measured fold scores for wrapped reproduce archived predictions within 10⁻⁸. All wrapped folds passed numerical checks. Ten plume fits reached the 2,000 km effective height ceiling (Aso-4 six, YTT three, Campanian one), as did the full Aso-4 fit. All failures remain in the scores. The plume uses approximate local uncertainty. Neither the ceiling nor convergence establishes physical feasibility.

### What a missing sector means

**Aira follow-up after visual inspection.** The plume extends 4 cm due west to 59 km versus 31 km wrapped. At Eguchihama, [G025](../data/inputs/aira-osumi-field-review-fitting.csv) is 2 cm. Wrapped maps 2.9 cm and the plume 34.9 cm. At the five measurements within 45° of west the median plume prediction divided by observation is 4.26 across fitted sites, 7.96 when geographically withheld and 12.83 when withheld by quadrant. Wrapped gives 1.15, 1.73 and 0.56. These are descriptive ratios of paired site values. The models were frozen before this check.

**[Vesuvius 1631](../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout).** Main transport turned from ESE to ENE. Late ash also reached north. West is plausibly upwind for the main fall, south could be crosswind, and ash was reported in Naples. The 214° gap cannot establish an ash-free sector. The workbook's 502 sites lacking primary readings have no reliable detection thresholds. The plume extrapolates an impossible grid peak of about 5 billion cm some 910 km south, 902 km from the nearest fitted site. Even wrapped misses 16 of 17 readings ≥16 cm.

**[Tajogaite](../data/audits/tajogaite-2021/README.md#duplicate-doubtful-and-zero-readings).** At 10–20 km in 45° sectors, both north and west have no fitted row. The western sector is water and the northern sector land on the modern [IGN shoreline](../data/audits/tajogaite-2021/POSITION.md). North has 88 field reports of no bed, west none. A threshold for original fallout is unknown. The new review command tabulates these differences without making a wind classification.

### All-site geological review

Four readers examined the paired plates separately from scoring. We checked all 229 eruption-level combinations on both grids at full, intermediate and proximal scales, including inner loops in the wider deposit. The plume never reaches 46 levels across 20 cases. Its single direction often gives smooth but overly rounded outlines, lost turns or a displaced inner loop. Wrapped can also create unsupported vent rings and distal protrusions. No repeated oscillations or systematic contour breaks at shorelines stood out. These are in-sample map checks. A miss means a measured bed at least as thick as the contour lies outside, unless a minimum or range is specified.

| Eruption | Main contrast from wrapped to plume, thickness in cm |
|---|---|
| Aira | The 4 cm tip swings from 105° to 94.5° and extends 248→468 km. At 64 cm the plume encloses 27 thinner readings versus three. |
| Aniakchak T1 | The 8 cm oval excludes the vent and 16 cm disappears despite ten measurements ≥16. |
| Askja | Rounded outlines replace the narrow eastern tongue. The shifted 64 cm loop misses 11/16 versus 4/16. |
| Aso-4 | The plume loses the turn from SSE to ENE and all 8–64 cm loops. Its 1 cm outline reaches 4,290 km SE. |
| B-Tm | The 64 cm loop shifts east, missing all six qualifying measurements and 13 minima. Wrapped also misses five and seven. |
| Calbuco | The 1 cm lobe broadens NE. The plume loses 16 cm despite 18 thick beds. Wrapped's 64 encloses only two thinner measurements. |
| Campanian | The eastern neck and SW shoulder disappear. Wrapped's 64 already misses all 14 qualifying measurements. |
| Cordón Caulle | The rounder SE lobe at 2 encloses 13 thinner readings versus six. It gains one thick bed. |
| El Chichón | The 1 cm lobe shifts from a doubtful SW extension to ESE. The plume loses 4 cm despite 16 qualifying measurements. |
| Fuji | Eastern 1 cm reach shrinks 104→50 km, short of an eastern station. The vent-centred 32 and 64 cm loops vanish. |
| Hudson | A narrower 8 cm fan misses 44/53 versus 31/53. Both miss the Laguna de los Flamencos cluster. |
| Hunga | No stations within about 57 km. The rounder 2 cm loop cuts across Tongatapu, missing nine versus none. |
| Ilopango | The outer fan turns south and 64–128 vanish. El Carmen's 120–190 maps to 132→54. |
| Kikai | The 128 cm loop loses its connection to the vent and excludes three nearby minima ≥200. The 2 cm tip extends 210→312 km. |
| Laacher See | Nearly circular contours replace the NE lobe. At 32 cm the plume conflicts with nine bounds or ranges versus one. |
| Mazama | The plume encloses all qualifying 64 measurements but loses 128–1,024 and flattens thick rim minima. |
| Minoan | The 32 cm reach expands 28→119 km yet still misses 9/11 measurements. The 64 cm loop moves east of the vent. |
| Enco | The 8 cm tip extends 56→148 km into a 263° sampling gap. Observations end at 23 km. |
| Huilo | The 512 cm loop moves off vent. Both 256 cm contours miss three ESE beds of 300–330. |
| Neltume | The broader 128 cm loop encloses 18/19 versus 12/19, but also an 8 cm bed. The 256 cm oval shifts north. |
| Pirehueico | Both point east. The displaced 128 cm loop misses 5/6 versus 1/6. |
| Mount St. Helens | A displaced 4 cm oval captures 25/30 versus none for the tiny wrapped vent ring, with four bound or range conflicts. |
| Novarupta | The plume smooths out the SW indentation and loses 128–1,024. At S6 a 637 cm bed maps to 665→117 cm. |
| Pinatubo C | The 8 cm reach expands offshore 79→133 km, crossing ranges ending at 6.2 and 6.5. |
| Reventador | The broader 1 cm oval excludes the vent. Misses fall 11→4 but it encloses two readings ≤0.3. |
| An-ei | Wrapped jumps from 45 km at 4 to 199 km at 2. The plume cuts 2 to 51 km and loses 128. |
| Bunmei | The 256 cm loop gains six thick measurements but also four thinner ones. The inner-to-outer turn disappears. |
| Satsuma | The 32 cm axis swings from SSE to SSW over sparse water. Misses rise 7→12 of 15. |
| Shikotsu | The 8 cm reach contracts 1,060→372 km and swings SE, missing marine core S189 at 28. |
| Tajogaite | Rounder 32 cm contours recover 31/42 versus 3/42 but still miss SW minimum R18. |
| Tambora | Broad WSW rings spread south offshore. The 64 cm loop vanishes despite 120 and 90 cm beds ESE. |
| Taupō | The 1 cm loop fills the western gap, reducing misses 12→6 but enclosing 21 thinner measurements versus five. |
| Tōya | The larger displaced 32 cm loop captures one of six thick beds versus none, still missing 80 cm NW. |
| Veiðivötn | Straight NE ovals lose the proximal turn and 32–256. Neither point-source geometry resolves the fissure. |
| Vesuvius 1631 | The nearly parallel 16 and 4 cm arcs close 3,732 and 3,826 km south. Wrapped reaches 10–59 km SE. Both fail. |
| Pollena | The 8 cm tip contracts 64→39 km and misses Ariano at 12. The 128 cm loop detaches from the vent. |
| YTT | Rounder 4 cm contours cut misses 26→9 of 54 but expand into the eastern gap. No 32–256 cm loops remain. |

The clearest next test is whether a displaced maximum can be constrained using phase-specific transport and search evidence, then recover concealed downwind sites without projecting large peaks into data gaps. These surveyed examples remain development cases.
