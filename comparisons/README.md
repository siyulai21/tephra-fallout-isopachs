# Cross-eruption results

Browse the fitted isopachs together or open a case for its observations, geological interpretation and thickness–area plot. [Isopach atlas (PDF)](wrapped-angular-covariance/three-scale-atlas.pdf) · [Eruption catalogue](../eruptions/README.md)

## Catalogue results

Across **29 eruptions and 3,718 accepted observations**, the geographic tests include 2,622 measured beds and 597 reported minima. At measured beds, the mean negative log score is 1.398 and nominal 95% intervals cover 90.6%. Each populated fold and then each eruption receives equal weight. Minima are scored separately as exceedances. 28 of 29 fits pass their map-integration, volume-draw and geographic-fold checks. [Volume and validation table](principal-volumes.csv)

**[Enco’s conditional interval](../eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) is unstable.** Its upper endpoint changed by 26.2% on the last refinement. The largest difference between the two integration rules for individual draws was 1.84%. The separate integrals of the pointwise median and quartile maps passed. When comparing cases, use the mapped component named on each page. Several reconstructions cover only a single fall bed.

[Survey extent](survey-extent.md) partitions each median-map volume by the convex hull and the distance to the farthest observation. The hull can span large gaps. Geographic holdouts test prediction away from the training sites.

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
