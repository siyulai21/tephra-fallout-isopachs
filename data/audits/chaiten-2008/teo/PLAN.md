# Does the preserved Lago Teo bed change the reconstructed field?

## Information before comparison

I have inspected the tabulation, drawings, depth corrections, chemistry, nearby records and lake setting, and know the earlier 329-site survey's median-map integral and the coastal sensitivity in progress. I have not evaluated the earlier predictive field at Lago Teo or fitted a lake edition. This follow-up is an influence check for a recovered record selected on evidence, with no claim of prospective calibration.

The target remains the earlier survey's asynchronous preserved bulk deposit. One closed-basin observation brings additional uncertainties in accumulation, retention, penetration into mud, focusing and compaction. The local eruptive material need not include every phase. The comparison cannot separate these effects from event attribution, radial position, spatial smoothing or land–lake differences.

## Fixed surveys

1. Omit the lake. Use the previous [coastal fitting CSV](../../../inputs/chaiten-2008-coastal-fitting.csv), SHA-256 `bb125a01929f738f46022eeedba6a1afcdc004fba259e064268e65a690a88927`. Its saved posterior has digest `bb92df99beedc5c2a6e05dedec0b7a7149a0df4d417e617218183bc260da858f`.
2. Use the [Teo fitting CSV](../../../inputs/chaiten-2008-teo-fitting.csv), SHA-256 `57e58470b2a8134a6576bfa9af31a7f23b58a560cae454035ecddc686d5d570b`. The single addition is `LT-LTT-1` at 72°42′22.4″W, 42°54′8.1″S. Use a 3 cm measurement per Moreno et al. [Table DR1](https://doi.org/10.1130/2015031) p. 14, also 9 minus 6 cm in the same table and Appendix 1 p. 2.
3. Replace that one thickness with 2 cm, rounded from the vertical span of the uppermost yellow section symbol. All other entries and coordinates remain fixed. This explicit disagreement between representations does not imply a 2–3 cm interval or establish a minimum.

Keep Chumildén in all three. Do not add the two inferred β loads from the other 330-row study. Do not select the reading by model agreement. A material revision of the provenance must precede any change of primary observation.

## Calculation

Use the accelerated all-site wrapped angular field, with automatic continuation, from `5570b366e13399526e18171dbd93b0278c415418`, engine SHA-256 `4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571`. Check matching input, training order and continuation. Use signed production posteriors with the same engine when available. If a production engine differs, replay its exact survey under the historical engine. Check the two engines' median predictions at the comparison locations and all three integrated quartile maps, flagging relative differences above 10⁻⁸.

* At the lake coordinate, compute the pre-inclusion central 95% interval and median of the latent field and of a hypothetical local preserved bed under the fitted observation process. Give lower-tail probabilities for both 2 and 3 cm. The second calculation has no separately estimated lake response. Predictions before inclusion are conditional on the surveyed geography and chronology.
* In all three fields report the latent median, 2.5th and 97.5th percentiles at that coordinate, at every earlier fitted place within 6 km of it using WGS84 geodesic distance and at Chumildén. List distances to the lake and observed measurements, limits or intervals alongside. The five nearby earlier places are `A5c-327`, `A5c-328`, `S-OP4`, `J-JC` and `J-JD`. Compare both absolute and fractional median changes against omission.
* Compare integrals of the pointwise 25th, 50th and 75th percentile maps over the same whole-Earth integration domain, retaining numerical diagnostics. Show the difference and ratio of the 50th-percentile integral against omission. Those three integrals do not describe joint uncertainty in volume. No additional posterior draws of integrated volume, maps or cross-validation are planned for the diagnostic fit.
* At a fixed distance of the lake from the vent, evaluate median thickness every 5° in WGS84 initial bearing from 0° through 355°. Give the largest absolute and fractional change with bearing, plus all sampled values. This checks how far the influence spreads in angle. The circle includes water and unsampled terrain.

Report all comparisons and retain any failures, even when an alternative weakens the interpretation. Changes after adding the bed are conditional effects on the fitted field. They cannot independently validate the chronology, sampling mechanism or posterior coverage.
