# Comparing numerical backends for fixed fallout models

Use the [study revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/f2287152cd5f324c3da7a11af550acd1b0a066a3) as the reference. The [7,200-quantile measurements](README.md) and [conditioning prototype](../enco-conditioning/integration.md) motivate a test of two independent implementation changes. Keep the default calculation available and unchanged. This is numerical verification on known surveys. It cannot establish that the model or the evidence is geologically adequate.

## What may change

- **reference** uses scalar component conditioning and the original marginal solver.
- **guarded-quantiles** inverts each Gaussian mixture using the new solver. It changes no likelihood or component identity. Share the initial sort across the three map percentiles. Reuse the [signed CDF equation](README.md#signed-equation-for-nearly-flat-regions) for nearly separated mixtures.
- **batched-conditioning** groups selected likelihood terms, retaining the prior screen, individual stopping tests and original ordering as in the [conditioning design](../enco-conditioning/integration.md). It keeps the original marginal solver.
- **accelerated** combines both. Each non-reference mode must be explicitly selected. Record the selection in both publication identity and the fit report. Reuse a completed fit only under the same backend, engine and regular publication identity. Do not run an experiment in the directory of an earlier publication.

## End-to-end checks

Compare reference and accelerated on a shared, fully specified small survey containing point measurements, a reported minimum, an upper limit and a two-sided interval. Require the same fit row IDs, event qualifiers, validation partitions, targets, model protocol, accepted contours, integration and validation flags. Check signed content and a second call with resume. Compare upper and interval event likelihoods, held-out scores, primary and bed medians, all mapped quartiles at the volume rules and coherent quantile endpoints. Test the component changes separately on the fixed production cases of both earlier studies. Preserve single-thread arithmetic and include tests where the new solver corrects a wrong result. Do not infer exact numerical identity at all locations from statistical agreement at a subset of probes.

Compare full principal fits on the new Mount St. Helens survey and at least one further new field table using the exact hashes in the [spatial allocation study](../field-identity/design.md). Recheck matching evidence, training and held-out records, continuation support, screening and draw diagnostics and contours. Use absolute tolerances of $10^{-7}$ for log predictions and held-out log scores, $10^{-8}$ for CDFs and relative tolerances of $10^{-6}$ for volumes. At near-zero thickness use log space before exponentiation when available. Investigate any changed discrete decisions and large discrepancies before interpretation. Posterior label ties, differing eigenvector signs and implementation-dependent arithmetic can affect individual draws. They must be reconciled if present. Timing is secondary to numerical agreement, including for sites far outside the survey.

Keep the [frozen transport trial](../transport-normalization/design.md) separate. The same numerical rules apply to all candidates within it. No timing improvement permits changing one arm or silently replacing an archived result.
