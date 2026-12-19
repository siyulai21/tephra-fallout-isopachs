# Can joint conditioning remove the inconsistency?

Development follow-up. We saw the [original](PLAN.md) and [sector](SECTORS.md) results, then the [coherence check](COHERENCE.md). For example, at S7 with the main Layers treatment and ρ = 0.5 the exponentiated layer forecasts add to 291 cm against 264 cm for the total. Freeze this numerical test before running it. It uses exactly the main locations, measurements, minimum convention, 2 km exclusions, length 8 km and ρ = 0.5. The earlier score comparison stands. No third-party information or new test set enters here.

## Experiment

Run paired and layers for all 32 single-station exclusions and the S5–8 gap. Keep both comparisons on the same 37 readings per treatment. Predict all components and total together at each held site. Use the Gaussian law on component logs from the original plan. Condition directly on all observations.

At each cumulative training site fix known E and H and subtract them from the reported total. Allocate the remaining positive thickness among W and any unknown layers using log ratios to W. With measured logs held fixed this change of variables from remaining logs to log remaining sum and log ratios has absolute determinant one. Substituting log total changes the density only by a factor constant in the ratios. Gaussian log density for all components of cumulative sites plus measured logs at isolated sites therefore gives the target for the unknown ratios. Other training variables marginalize out. Derive and check the transformation.

Use self-normalized importance sampling. Center at the best mode found from prior log ratios and from equal allocation. Check convergence and gradient. Use a Gaussian proposal based on the inverse Gauss–Newton precision there. Draw remaining target logs by exact conditional Gaussian simulation given each allocation. Use common positive weights for targets and components, forming every draw's total by addition before taking logs. This is an approximation to conditional expectations. Record mean logs and check Jensen. Keep projection forecasts and cases with poor diagnostics visible.

Use four scrambled Sobol sequences with seeds 20261219–20261222. Check 8,192 and 32,768 points per scramble. Combine by averaging normalized estimates across scrambles. Require agreement within 0.01 log between sizes and at most 0.02 range across fine scrambles for all log means, effective sample fraction `1/(N sum w²)` at least 0.02 and largest normalized weight below 0.01 per fine scramble. For a failing fold try 131,072 points with the same seeds, comparing to 32,768. Record any continuing failures and withhold comparative interpretation if incomplete. Use blocks to limit memory. Check with independent low-dimensional integration and exact conditioning identities. These are numerical screens and cannot guarantee discovery of rare modes.

## Decision

Compare paired and layers as in the first plan, retaining the original 0.05 threshold, majority and gap criteria. Compare with the corresponding affine predictions. A reversal of the outcome on these targets would motivate a new study across other couplings and surveys. Preserving coherent totals alone justifies a reusable prototype if numerical checks pass. If they fail, retain the derivation and diagnose the failures before further use. Do not change the released estimator.
