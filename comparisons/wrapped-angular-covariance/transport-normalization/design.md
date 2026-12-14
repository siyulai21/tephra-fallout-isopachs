# Test how the transport prior controls unsampled fallout

This plan precedes the paired calculations. The problem was found by inspecting the released Enco draws and then the other case packets. Those 29 cases and the existing synthetic suite are development data. Use the [fixed catalogue revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) for all three comparisons. Keep subsequently discovered observations and independent synthetic challenges separate.

## Failure to explain

The regional kernel is scaled to one metre of thickness at the vent before residuals. Its maximum can lie downwind. In a plane, the exponent alone can grow by $D=\alpha s(1-\sqrt{1-e^2})$ log units. At the largest core, largest eccentricity and shortest reach in the prior, this is over 250 log units. Numerical integration can converge for a field that is geologically impossible. Check the shape weights, tail frequencies and sensitivity to the prior, alongside numerical convergence.

## Comparisons

1. Reproduce the released all-site fit with its local direction correction where supported.
2. Subtract $D$ from the log kernel everywhere. This removes the exponential amplification of the integral over a plane at fixed attenuation and core scale. Relative directional gradients and the possibility of downwind maxima remain. The amplitude prior changes, including its implications for eccentric shapes that fit observations away from the vent.
3. Taper the advection term by $1-s/q$. Its contribution now vanishes faster than quadratic in radius at the vent. This keeps the vent reference but suppresses off-vent maxima in the undiluted mean. Evaluate the risk of degrading directional structure.

Both proposed changes apply before angular dilution and the Gaussian field. Neither bounds the posterior volume. Retain all draws. Keep other priors, inference settings, accepted rows, units, reported-minimum convention, partitions and integration domain fixed. Use training coordinates for all data-dependent model terms. Compare updated numerical algorithms separately from changes to the physical assumptions.

## Evidence for a decision

- Compare buffered geographic, quadrant and outer-distance forecasts against the same sites. For measured beds report mean negative log predictive density on log thickness, 50% and 95% coverage, directional error and the largest case losses. Score minima as exceedances. Keep upper and interval events separate. Give each populated fold equal weight within its eruption and then each eruption equal weight. Show the paired case differences and uncertainty in the average across eruptions. Related deposits and preferential site selection limit interpretation.
- Compare whole-Earth pointwise median and quartile map integrals, coherent volume quantiles, independent refinements, spill beyond the most distant site and implausible tail mass. Draw maxima depend on sample size. Use the numerical criteria of the release and disclose any failures. Check for displaced problems in the mapped field as well as a more stable integral.
- Compare known-volume recovery, footprint overlap and uncertainty in missing sectors. Inspect full, intermediate and proximal contours and thickness–area alternatives before replacing any released field. Check Enco, Pirehueico, the Sakurajima cases and Hudson for unconstrained transport. Recheck Pinatubo, Minoan and Mazama for regression in proximal geometry.
- Prefer a common physically defensible rule that removes the identified instability without a material aggregate loss in held-out predictions or recovery of synthetic deposits. A change of 0.02 in mean measured log score corresponds to about 2% in geometric mean predictive density. Use this and one percentage point in 95% coverage as practical review flags, not statistical significance tests. Document tradeoffs and counterexamples. If the evidence does not justify a release, retain the study, flag affected results and continue testing.
