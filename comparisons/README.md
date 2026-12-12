# Cross-eruption results

Browse the fitted isopachs together or open a case for its observations, geological interpretation and thickness–area plot. [Isopach atlas (PDF)](wrapped-angular-covariance/three-scale-atlas.pdf) · [Eruption catalogue](../eruptions/README.md)

## Catalogue results

Across **17 eruptions and 2,495 accepted observations**, the mean geographic negative log score is 1.488. Mean coverage of nominal 95% intervals is 90.9%. Each eruption receives equal weight. The original packet scores count fitted minima as point events. 17 of 17 fits pass their map-integration, volume-draw and geographic-fold checks. [Volume and validation table](principal-volumes.csv)

Geographic holdouts test prediction away from the training sites. The field-evidence table also scores measured beds separately and evaluates reported minima as one-sided evidence. [Validation by field evidence](field-validation.csv) · [Scoring rules](../docs/methods/reported-minimum-fitting.md#holdout-reporting-by-field-evidence)

The isopach atlas gives the count of records inside the outer contour and identifies cases where the 1 cm floor encloses fewer than 90%. Thickness–area extrapolations can assign substantial volume beyond the observed range. In the published synthetic tests, the conditional intervals contain 9 of 14 known volumes. [Map conventions](../docs/OUTPUTS.md) · [Volume calculation](../docs/methods/wrapped-volume.md) · [Known-volume tests](wrapped-angular-covariance/known-volume.csv)

## Field evidence and sensitivity

| Eruption | What the study tests |
|---|---|
| Aira and Shikotsu | How alternative field readings, distal cores and geographic coverage affect their respective fits. [Aira field decisions](../eruptions/aira-osumi/README.md#sensitivity-to-field-decisions) · [Shikotsu field decisions](../eruptions/shikotsu-1/README.md#sensitivity-to-field-decisions) |
| Aso-4 | Moving Hole 795A to its archived position and withholding the Shatsky or northern Okinawa Trough bed. [Core positions and omission tests](wrapped-angular-covariance/aso-occurrences/README.md) |
| Tōya and Aso-4 | How a continuous bed, a patch-bearing sample, a peat-hosted ceiling and two independent beds change local thickness and contour reach. [Five core records and matched refits](wrapped-angular-covariance/core-reinspection/README.md) |
| Campanian Ignimbrite | How Mediterranean core correlations, eastern field evidence and weaker site bounds affect the 220-observation fit. [Occurrence review](wrapped-angular-covariance/campanian-occurrences/README.md) |
| Minoan | The influence of the near-vent survey, disputed marine readings and site-specific bounds. [Field-interpretation study](wrapped-angular-covariance/minoan-occurrences/README.md) |

### Method under review

The [source-gradient comparison](wrapped-angular-covariance/source-gradient/README.md) tests a local slope with and without extra bed variability. It includes [matched three-scale maps](wrapped-angular-covariance/source-gradient/README.md#three-scale-atlas), geographic predictions, omission tests and the four volume calculations. The catalogue continues to use the released all-bearing fit.

### Earlier Campanian editions

The 201-observation Black Sea study tests the BSC_721 bed and the ceiling at 24-GC3. The 200-observation northern-flank study varies six archive bounds. An earlier Adriatic study tests a central core, and the transport study compares two continuations across thirteen surveys. Each study retains its matched inputs and predictions. [Black Sea](wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern bounds](wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Adriatic constraint](wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Transport comparison](wrapped-angular-covariance/campanian-flank/README.md)

Earlier catalogue editions remain available at their publication revisions. [Thirteen-eruption release](https://github.com/siyulai21/tephra-fallout-isopachs/blob/cab7c540/comparisons/README.md) · [Source-separated catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions) · [Wrapped development revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7708ecae30f743a011a2cf5d2050f4c16df753eb)
