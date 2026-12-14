# Does a detection limit erase the value of distant observations?

**Secondary development experiment designed before generating the new noises.** The preceding [two-shape protocol](../PLAN.md) and [analytical study](../README.md) are known. On the three mean log profiles of the larger truth, using upper limits below 0.2 cm instead of exact readings changed shape probabilities from above one half to below. The fixed profiles give no repeated-survey probabilities. This study asks whether a properly modelled reporting limit also damages classification under repeated independent Gaussian noise. It uses the exposed analytical geometries only. It is not an estimate of the real-world rate of non-detection or a protected forecast challenge.

## Data, estimand and decisions

Use the same fixed 50 and 121.3113689074978 km³ physical fields (broad scale 1,250 or 2,500 km, units cm) with true additive log amplitude zero. Use both truths, both the first 72 inner and all 96 measurements, and the three published layouts in the order 72437, 191411 and 333667. Each layout and generating field is a separate target. Use only the coordinates, order, fields and masks defined by the [first study](../PLAN.md). Preserve its three design dependencies and [receipt](../receipt.json) with SHA-256 `b5d9513c614d914c40bfb8b2b30b4154c65b95be177605b5872441f84209702e`. Neither use nor reconstruct any realized error vector, fitted model packet, score or ranking from a calibration trial. Use the opening study's geometry-only routine, including the required generator advancement for layout construction.

Generate **65,536 new independent 96-element standard Gaussian vectors per layout**. Use PCG64, initial seed sequence `[241214, 4387, layout, batch]` with zero-based batches 0–63 containing 1,024 vectors each, generated in one `standard_normal((1024, 96))` call per batch. Multiply by 0.40 in natural log units. Use the same noise across truths, observation rules, both masks and all decision rules for that layout. No redraws, stream selection, extension or substitution of earlier errors. These are 196,608 new vectors before applying the paired conditions.

Compare three reporting rules on **noisy** readings. First, observe all log readings. Second, replace readings below 0.2 cm by an upper limit. Third, also report readings above 100 cm as a lower limit. Retain exact equality as measured. Keep all sites, including every non-detection. Use independent Gaussian observation errors in the likelihood with the known standard deviation, Gaussian tail probabilities for the indicated reports and fixed shape prior odds of one. Use three rules from the previous study, the known-amplitude oracle, shared amplitude and independent volume, with the **unshifted reference** prior. Classify as shape 1 at positive log odds, otherwise shape 0. Report ties and numerically indeterminate cases separately.

## Comparisons and precision

The primary question is how much floor reporting changes the probability of wrong-shape selection for the **broad 121.31 km³ truth, all 96 sites, independent volume**, separately in each layout. Report the difference (floor minus exact) in percentage points. Require a positive simultaneous lower limit in all three layouts to claim a consistent penalty. Test the inference from the mean profile directly. Does the probability of choosing the wrong shape under floor reporting exceed one half? A probability under one half can coexist with a meaningful increase in error. Treat an interval that includes one half as unresolved for that decision.

Compute all 108 conditional error probabilities (3 layouts × 2 truths × 2 masks × 3 reports × 3 rules). For each layout and truth record paired switches in both directions on each of the following edges.

* For every mask and rule, floor minus exact and both limits minus floor (72 edges).
* For every mask and report, independent minus shared and shared minus oracle (72 edges).
* For every report and rule, all 96 minus inner 72 (54 edges).

Count both wrong only on the first-named condition and wrong only on the second, using the same noise vector. The difference in those probabilities gives the error contrast. Also report the average of both conditional risks per design, mask, report and rule. Compare the value of adding the outer rings under exact and floor reporting by differencing the corresponding contrast limits. Do not infer the coverage of a survey of only detected sites, which is a different likelihood. Do not pool layouts, optimize thresholds, drop the smaller truth or treat the resulting configurations as independent trials.

Use two-sided exact binomial Clopper–Pearson intervals for all **504** proportions (108 rates plus two directional rates on each of 198 edges) at total family error 0.05 by Bonferroni. For unresolved numerical classifications count every compatible outcome when maximizing a count and only certain outcomes when minimizing it. Use the lower endpoint from the minimum count and upper from the maximum. Subtract opposite endpoints for contrasts, add corresponding endpoints for averages. This conservative rectangular interval construction requires no independence across conditions. Show the uncertainty due to this simulation separately from numerical error and scientific generalization. An observed zero count is never proof of zero probability.

## Calculation and failure controls

Compute both log evidences with common constants dropped only if identical across shapes. The oracle likelihood is a direct product in log space. For the amplitude rules integrate over $a$ using the underlying proper density. A uniform lattice is suitable here. Think of a censored vector as an integral over all compatible exact vectors. Given the full vector and a prior component, the Gaussian dependence on $a$ has variance $v=(n/0.40^2+1/16)^{-1}$. The infinite step-$h$ lattice sum including the step weight has relative error at most

$$
2\sum_{k\ge1} e^{-2\pi^2 v k^2/h^2}
\leq \frac{2e^{-2\pi^2 v/h^2}}{1-e^{-2\pi^2 v/h^2}}.
$$

This follows from the Fourier series of the periodized normal, taking absolute values of all nonconstant modes. The bound is uniform in the location of the Gaussian. Positive integration over the compatible readings and summation over prior components preserve it. Truncate on a symmetric lattice with endpoints ±2.40 and step 0.02 in log units. Repeat on every second node with step 0.04. Use **full** weights at the outermost nodes. For either tail bound the omitted sum by the endpoint times $r/(1-r)$ with $r$ the ratio of the endpoint to its first inward neighbour. This uses log concavity of the Gaussian densities, the one-sided Gaussian probabilities and the [volume mixture](../../ORDER.md). If a required ratio is one or greater, or a relative truncation allowance exceeds $10^{-10}$, withhold that batch for diagnosis. Use log sums or relative weights to avoid underflow. The proof of the lattice bound applies in real arithmetic.

For each log odds require agreement of the two mesh sizes within $10^{-7}$. For simulation decisions mark $|\text{log odds}|\le10^{-7}$ as unresolved. This is a numerical sensitivity floor, not a floating point certificate. Also require the following checks before interpretation.

* Reproduce the uncensored analytical odds on each row within $10^{-7}$ and compare the 36 exact-report rate intervals with the prior study's analytic risks. Reconcile any failure of agreement, allowing for simulation error. Report any analytic risk outside its interval. Do not rerun with new seeds.

* Independently integrate the first survey of batch 0 under each layout, truth, mask and reporting rule for both variable-amplitude rules. Use the earlier adaptive direct likelihood or a distinct conditional mixture quadrature. Require agreement of log odds within $10^{-7}$. Reproduce the known noise-free profiles as a diagnostic. Include manufactured tests of reversed bound direction, the lattice truncation guard, prior relabelling, pairing, incompatible counts and uncertain decisions.
* Record the hashes of each generator block and inputs, software versions, exact commands, numerical checks, per-condition counts of all report types, uncertain cases and all sufficient counts for final limits. A completed layout and batch is a recovery unit. Require all 192 disjoint units and the full set of contrasts. Stop interpretation and retain the evidence if a guard fails. A bug fix requires separate documentation before the affected calculation is replayed. This is a new development study. Do not modify the earlier decision tables.

The hoped-for result is to learn whether a detection model can recover information that a single mean profile appears to lose, where station reach helps and which errors trade off. No outcome here changes the catalogue or authorizes promotion of a volume prior.
