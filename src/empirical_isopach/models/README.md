# Fallout model

[Wrapped angular covariance](wrapped_angular/README.md) fits one whole-Earth primary thickness field to all accepted observations. [Methods and validation](../../../docs/methods/wrapped-angular-covariance.md)

## Experimental allocation of observed thickness

The [Novarupta development study](../../../comparisons/phase-fields/novarupta/README.md) found that separately projected log totals and component logs can be incompatible. The conditional model uses one distribution over positive components given fully or partly resolved sums and isolated layers. The [mathematics](../../../comparisons/phase-fields/novarupta/METHOD.md) describes its sampling checks. Keep this model opt-in. The existing wrapped estimator supplies the released maps.

**Acceptance check for the installed implementation, 19 December 2026.** Starting at `f9ec92632d44b569ccbd1d9fcfdd2debe6d4efd0`, retain the complete [Student proposal replay](../../../comparisons/phase-fields/novarupta/TAILS.md) with the same inputs, masks, proposal and seeds. Require all 66 integrations and 74 scored rows, the same stopping checkpoints and log forecasts within 0.000001. This is a software replay on known outcomes. For additive summaries compute component means by integrating out conditional Gaussian innovations analytically, then sum in cm. Test against a known conditional lognormal distribution and one-dimensional physical-space quadrature. Report the numerical stability of these additional means separately. Check that their logs vary by at most 0.02 across scrambles and 0.01 across the last two sample sizes. Flag unresolved means. Do not use arithmetic means for the existing log forecast scores.
