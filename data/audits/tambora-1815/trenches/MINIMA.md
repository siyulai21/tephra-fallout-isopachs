# Can learning a lower limit alone explain the vent change?

17 December 2026 UTC. Follow-up chosen **after** seeing all 22 [profiles](fits.csv) and [effects](contrasts.csv) at `e23ac6c5870d75dcc85c2c1e583ac08161f0a12d`. Including one threshold at face value lowered the vent by over 10% every time. On the reduced background the nearest radius also changed. Freeze this diagnostic before inspecting new posteriors. Use the [same model, controls, six thresholds and common central position](PLAN.md). No shifts, new field claims, independent validation or change in the fitting convention.

## Separate the site from the observation

For each control, keep the original evidence. Compute the finite mixture with the original geometry, then with the geometry the model uses when the proxy is present. Recompute **all** location-dependent prior terms including angular support with the extra site. Leave its thickness out. Call the latter the location-only calculation. Compare each vent median with the corresponding result from fitting the threshold. Report the location effect relative to omission and the point effect relative to location alone.

Check the original vent against the [saved control](fits.csv) within 0.001 cm. Check the augmented geometry against each actual centre fit, including its continuation and nearest radius (0.000001 km). Require the standard posterior diagnostics and original numerical engine. Preserve any mismatch before investigating. Stop the comparison for a failed control.

## A test that needs no assumption of independence

Use the location-only mixture. Let V be latent thickness at the vent, F its CDF, and Y predicted preserved bed thickness at the regional proxy, including the ordinary preservation term and no extra measurement error. At each threshold L compute p = P(Y ≥ L) and the marginal rank of the point-fit vent median m. If the only new information is the event Y ≥ L, a conditional median must fall between the original quantiles at p/2 and 1 − p/2. At least half the event mass must be on each side of that median. This holds for every dependence structure.

Test both edges with probability tolerance 0.0001. A rank below p/2 or above 1 − p/2 by more than that margin excludes an event-only explanation within that mixture. Otherwise leave the question open. Report the actual margins. Cross-check p by survival and complemented CDF within 1e-8, endpoints by CDF within 1e-7. Keep the 10% descriptive scale for median shifts. This tests a pure threshold model. A decision to report a particular layer can be informative even after conditioning on exceedance. The diagnostic does not model that selection, determine how much is missing, prove a new law or bound the volume.
