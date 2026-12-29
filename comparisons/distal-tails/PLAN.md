# Can the last exponential slope predict distant beds?

Development experiment, 18 December 2026 UTC. Before generating the alternatives, the director knew the [full-map comparison](../novarupta-1912/EXPONENTIAL.md), previous forecast results including underprediction and the sizes of the archived distal folds. This catalogue has been used for method development. Reserve new surveys for confirmation.

## Evidence and rivals

Freeze `24e9d95317c3ce30685e9559d4566783a4ee9435`. Use **all 35** rows of [the volume catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/24e9d95317c3ce30685e9559d4566783a4ee9435/comparisons/principal-volumes.csv) (SHA-256 `c897c1c606a274b4754ac311099af2300491dc23092285040a232805bde9a867`), with the named deposits, accepted input hashes and registered vents at that revision. Use the exact `distal-0` training and test IDs in each published `partitions.json`. Check the buffer, linked and coincident exclusions. No new split or tuning. Check [qualifiers](../../docs/methods/reported-minimum-fitting.md) against the registered inputs.

A curved outer profile could put too much fallout too far away. Alternatively, imposing the last slope could suppress a real diffuse deposit or deepen a directional miss. A volume law has no azimuth. Test **one** spatial assumption. Keep the direct median map's ordering everywhere. At a cell or site with direct thickness $t<t_*$ cm assign

$$
t_* \exp[-k(\sqrt{A(t)}-\sqrt{A(t_*)})]
$$

where $A$ is the training map's complete superlevel area in km². Use the [principal exponential](../../docs/methods/wrapped-volume.md) including training site brackets, majority hull screen then site-only fallback, original segment selection, outer anchor $t_*$ and final rate $k$. Preserve thicker columns. Report unavailable curves. Test the mathematical assumptions including ties. No assumption of circular deposits or monotonicity with vent distance.

## Execution and decision

1. The archive lacks the training-only area curves. Reconstruct each from its training set with the current accelerated wrapped model and training geometry, standard 193 × 240 median grid over WGS84 Earth and the release contour calculation. Check training IDs and numerical diagnostics. Compare native site log medians with archived primary medians (flag differences above 0.001). These are latent map predictions, distinct from predictive bed medians. Use only the training grid for both predictions. Check site interpolation by repeating the comparison with native point values on the same area curve. Check area quadrature at higher angular order. Flag differences over 0.01 in mean paired log loss for a survey, sign changes beyond rounding and failed fits. Preserve failures and narrow claims where needed.
2. For every **measured bed** compare absolute natural log error, exponential minus direct. Average first by survey then equally across eligible surveys with measurements, keeping unchanged sites. Also pool beds, isolate predictions below the training anchor, count signs, inspect signed errors and remove one survey at a time. Report Novarupta and the full-map exception B-Tm even if unsupported. Do not select sites by observed depth. Treat minima as one-sided exceedance events, upper limits and ranges separately. Count point predictions satisfying each constraint. These diagnostics supply neither probabilities nor measured thicknesses.
3. A difference of 0.05 in mean absolute log error (about 5% in geometric mean error factor) is a practical comparison threshold here. Look for agreement in direction across weights, single-survey removals and numerical checks. Preserve counterexamples. Mixed or small contrasts leave the ranking sensitive. No significance test, independent validation, change to the released estimator or inference about true total volume from preferentially visited sites.
4. Seek separate checks of membership, mathematics and arithmetic. Keep scratch runs separate and preserve enough for reproduction. Start up to three single-thread fits together. Reassess if projected cost exceeds two CPU hours or a check fails. Retain the complete roster and record gaps even if a subset must wait.
