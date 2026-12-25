# Effect of admitting the Chumildén estimate

This follow-up to the [original plan](../PLAN.md) specifies numerical choices after seeing the 328-site discrepancy and hearing that the director started the new fit. I have seen the pre-inclusion survey and the [prediction comparison](../challenge/README.md). I have not inspected the 329-site field, volumes or the results of these alternatives. The aim is to separate influence on the reconstructed field from evidence on what fell at any one site.

## Fixed comparisons

Keep all 328 original rows from fitting SHA-256 `ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b`. Omission is the [earlier fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-west/before). The coastal survey appends one estimate of 2 mm at the settlement, fitting SHA-256 `bb125a01929f738f46022eeedba6a1afcdc004fba259e064268e65a690a88927`. Make these **five single changes** to that coastal survey, each independently.

1. Move the estimate from the settlement (GeoNames 3884914) to the official label for locality 104012008, a displacement of 2.30 km.
2. At the settlement use a 1 mm point estimate.
3. At the settlement use a 4 mm point estimate.
4. At the settlement use an interval observation of 1–4 mm.
5. At the settlement retain the 2 mm point estimate with extra independent natural-log standard deviation ln(2). All other observations keep their original error treatment.

These factors of two and the interval mark diagnostic scenarios. They are **not** source bounds, a known distribution for reading error or a correction for redistribution. The extra log error is in addition to the fitted observation process. Avoid treating the alternatives as independent evidence. Do not introduce any Talcán measurement, the separate two inferred β minima, or substitutions in other sectors.

## Fixed outcomes

Use the same all-site accelerated field with automatic continuation as in the [pre-inclusion check](../challenge/README.md). Use the archived model code at `5570b366e13399526e18171dbd93b0278c415418`. Confirm matching input, continuation and training IDs for both principal packets. If the new packet uses a different release, independently refit its exact survey with this historical engine. Check the production mapping against that replay before assuming numerical identity. Log the engine, survey and recipe hashes, posterior and integration checks, and CPU and elapsed time. Retain inconvenient differences.

* Compare the integrals of the 25th, median, and 75th percentile maps over the Earth. Distinguish them from quantiles of joint volume. Compare contributions to the median-map integral in the western half-plane, northeast quadrant and southeast quadrant, also inside a 30 km equal-area radius. Use the standard two integration rules and keep their discrepancy.
* Compare pointwise latent predictions at the settlement, the wider locality label, and the closest earlier observed coordinate, F30. For the settlement and wider locality report central 95% latent intervals and medians. Inspect the shift over the [fixed 250 m screens](../challenge/README.md). Retain both ratios and absolute differences. Predictions after inclusion are conditional on each scenario and are not a validation score.
* On the geodesic toward the settlement and two flanking bearings 22.5° either side, evaluate the median profile every 0.5 km to 150 km. Record the last sampled distances at or above 0.1, 0.5, 1, 2 and 4 mm and flag any thresholds still reached at the outer edge. Avoid implying continuous coverage or a closed isopach.
* Report every conditional result that passes the numerical checks and identify failures. Skip new publication maps, draws of joint volume and cross-validation for diagnostic alternatives. Compare positions, thickness readings and likelihood assumptions separately.

Subsequent interpretation will consider deposition chronology, wind and retention independently of model fit. No placement or observation model will be selected for better agreement with the prior field.
