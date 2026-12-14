# Cross-eruption results

Browse the fitted isopachs together or open a case for its observations, geological interpretation and thickness–area plot. [Isopach atlas (PDF)](wrapped-angular-covariance/three-scale-atlas.pdf) · [Eruption catalogue](../eruptions/README.md)

## Catalogue results

Across **31 eruptions and 4,231 accepted observations**, the geographic tests include 3,029 measured beds and 637 reported minima. At measured beds, the mean negative log score is 1.403 and nominal 95% intervals cover 90.7%. Each populated fold and then each eruption receives equal weight. Minima are scored separately as exceedances. 30 of 31 fits pass their map-integration, volume-draw and geographic-fold checks. [Volume and validation table](principal-volumes.csv)

**[Enco’s conditional interval](../eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) is unstable.** Its upper endpoint changed by 26.2% on the last refinement. The largest difference between the two integration rules for individual draws was 1.84%. The separate integrals of the pointwise median and quartile maps passed. When comparing cases, use the mapped component named on each page. Several reconstructions cover only a single fall bed.

[Survey extent](survey-extent.md) partitions each median-map volume by the convex hull and the distance to the farthest observation. The hull can span large gaps. Geographic holdouts test prediction away from the training sites.

The [La Palma study](../eruptions/tajogaite-2021/README.md) illustrates why local bed predictions and whole-Earth volume need separate evaluation. Geographic intervals cover 260 of 262 measurements. The primary median still falls below all 14 readings within 1 km and assigns 86.5% of the integrated volume to the region beyond the farthest fitted site. At [Calbuco](../eruptions/calbuco-2015/README.md) three points remain for training when the main lobe is withheld.

## Where predictions fail

These investigations keep the [29-eruption edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) fixed so changes to the catalogue do not change the comparisons.

- **A missing layer matters differently at each end of a sequence.** At [37 complete Pollena sections](wrapped-angular-covariance/enco-pollena-components/README.md), the median sum is 1.15 times the main bed but 7.5 times the late ash. Hiding one or the other changes which rule best predicts the sum. Loss of material at genuinely incomplete sections may follow another process.
- **A derivative at the vent can mislead.** In all 29 [historical regional fields](wrapped-angular-covariance/enco-vent/README.md), the limiting probability of some increase among 16 rays exceeds 55.8%. At Askja the same event at 100 m has probability below 5 × 10⁻²³. Only one survey has an observation within 1 km.
- **The ranking depends on what is left out and how it is scored.** In the original 29 surveys the wrapped bed forecasts beat geometric inverse-distance weighting on 24 geographic tests. The geometric control has smaller average error when quadrants are held out. The arithmetic ranking on those quadrants [reverses when beds receive equal weight](wrapped-angular-covariance/idw-control/balance/README.md). [Paired predictions and local controls](wrapped-angular-covariance/idw-control/README.md) include separate results for revised Mount St. Helens, Calbuco and La Palma.
- **Distal beds were often thicker than predicted.** At 267 measurements beyond every training radius, nominal 95% intervals covered 77.9%. Inside the training hull they covered 93.8%. Three eruptions account for 40 of the 55 distant observations above their upper limit. [Distances, coverage and influence checks](wrapped-angular-covariance/calibration/extrapolation/README.md)
- **The test design affects what a score means.** The [same 696 outer beds](wrapped-angular-covariance/calibration/field/README.md) can have nearer neighbours after an entire outer band is withheld than after geographic blocks are withheld. Reweighting [shared survey locations](wrapped-angular-covariance/calibration/overlap/README.md) changes the sign of some average log-score differences.
- **Stable numerical estimates can be physically implausible.** The [volume-tail audit](wrapped-angular-covariance/enco-tail/README.md) finds impossible deposits in Enco simulations. A [continuous-area calculation](wrapped-angular-covariance/continuous-volume/README.md) also finds an Earth-volume exceedance probability of at least 0.241% at Enco and 1.39 per million at Pollena. The problem persists in both cases before model components are discarded.
- **The first screen can miss correlated evidence.** In [eight checks on four surveys](wrapped-angular-covariance/calibration/screen/README.md), the joint probability discarded stayed below ten parts per million. In one synthetic test with 32 limits at a single site, the same rule discarded 61%. The usual diagnostic measures the product of marginal probabilities.
- **Giving volume its own prior changes this failure.** In an [independent-volume experiment](wrapped-angular-covariance/volume-prior/README.md), six variants put at most 0.132% above Earth volume at Enco, below the original 0.241% floor. Across three surveys the pilot upper endpoints varied too much in 25 of 27 comparisons. Neither observation determines the actual size of a deposit.
- **Low probability can have a large effect on the expectation.** At [Pirehueico](wrapped-angular-covariance/enco-tilt/pirehueico.md), the two selection steps discard about 0.00685% of the posterior probability. Those components alone contribute at least 175,900 km³ to the model's expected volume, an extreme extrapolation in directions far from the surveyed sites.
- **Extreme volumes are possible before fitting.** In the historical 29 survey geometries the [original transport prior](wrapped-angular-covariance/enco-radial-prior/README.md) assigns at least 1/192 probability to a volume larger than Earth. Reducing the variation around that transport trend in the tested ways leaves the bound intact.
- **Expected volumes and upper percentiles tell different stories.** For the full conditional distributions at [Enco and Pirehueico](wrapped-angular-covariance/enco-tilt/README.md) and [Pollena](wrapped-angular-covariance/enco-pollena/README.md), the original model has the largest expected volume, followed by planar normalization and then tapered advection. Rare enormous predictions can dominate these means. [Tighter probability bounds](wrapped-angular-covariance/enco-rearrangement/README.md) still leave open whether either revision puts Enco’s 97.5th percentile below 100 km³.
- **Sampling precision varies by quantile.** Across the 29 surveys, [Monte Carlo ranges](wrapped-angular-covariance/calibration/monte-carlo/README.md) are generally wider for the 97.5th percentile than the median. The simulation can leave an apparent difference between methods unresolved even when both pass the numerical checks.
- **Small contour differences need a resolution check.** On analytic footprints, [equal rotations](wrapped-angular-covariance/calibration/resolution/README.md) give unequal computed overlap on sparse grids. The follow-up compares alternative grids with predeclared criteria on separate shapes.

## How to read the scores

The original packet columns `geographic_negative_log_score` and `geographic_point_coverage95` retain the fitting convention, including minima as points. The `geographic_measured_*` columns use records classified as point measurements, including some thicknesses derived from mass loading. The `geographic_minimum_*` columns evaluate reported minima as one-sided evidence. Scores for point densities and probabilities of bounds are on different scales. An empty score means that the survey contains no records in that group. [Validation by field evidence](field-validation.csv) · [Scoring rules](../docs/methods/reported-minimum-fitting.md#holdout-reporting-by-field-evidence)

The isopach atlas gives the count of records inside the outer contour and identifies cases where the 1 cm floor encloses fewer than 90%. Thickness–area extrapolations can assign substantial volume beyond the observed range. In the published synthetic tests, the conditional intervals contain 9 of 14 known volumes. [Map conventions](../docs/OUTPUTS.md) · [Volume calculation](../docs/methods/wrapped-volume.md) · [Known-volume tests](wrapped-angular-covariance/known-volume.csv)

## Proximal direction

The [matched comparison on 17 eruptions](wrapped-angular-covariance/local-direction/README.md) shows where a dense inner survey resolves a local direction. It includes the 12–14 cm Pinatubo contours, the Minoan inner sector tests, the 23 new An-ei localities and the checks on the distal volume tail.

## Field evidence and sensitivity

| Eruption | What the study tests |
|---|---|
| Aira and Shikotsu | How alternative field readings, distal cores and geographic coverage affect their respective fits. [Aira field decisions](../eruptions/aira-osumi/README.md#sensitivity-to-field-decisions) · [Shikotsu field decisions](../eruptions/shikotsu-1/README.md#sensitivity-to-field-decisions) |
| Aso-4 | Moving Hole 795A to its archived position and withholding the Shatsky or northern Okinawa Trough bed. [Core positions and omission tests](wrapped-angular-covariance/aso-occurrences/README.md) |
| Tōya and Aso-4 | How a continuous bed, a patch-bearing sample, a peat-hosted ceiling and two independent beds change local thickness and contour reach. [Five core records and matched refits](wrapped-angular-covariance/core-reinspection/README.md) |
| Campanian Ignimbrite | How Mediterranean core correlations, eastern field evidence and weaker site bounds affect the 220-observation fit. [Occurrence review](wrapped-angular-covariance/campanian-occurrences/README.md) |
| Minoan | The influence of the near-vent survey, disputed marine readings and site-specific bounds. [Field-interpretation study](wrapped-angular-covariance/minoan-occurrences/README.md) |

### Earlier Campanian editions

The 201-observation Black Sea study tests the BSC_721 bed and the ceiling at 24-GC3. The 200-observation northern-flank study varies six archive bounds. An earlier Adriatic study tests a central core, and the transport study compares two continuations across thirteen surveys. Each study retains its matched inputs and predictions. [Black Sea](wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern bounds](wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Adriatic constraint](wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Transport comparison](wrapped-angular-covariance/campanian-flank/README.md)

Earlier catalogue editions remain available at their publication revisions. [Thirteen-eruption release](https://github.com/siyulai21/tephra-fallout-isopachs/blob/cab7c540/comparisons/README.md) · [Source-separated catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions) · [Wrapped development revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7708ecae30f743a011a2cf5d2050f4c16df753eb)
