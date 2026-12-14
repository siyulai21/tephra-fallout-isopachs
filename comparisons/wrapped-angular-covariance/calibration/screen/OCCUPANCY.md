# Which component identities have positive weight in the stored posterior?

The [first selection](FIELD.md) excludes some prior components before the joint likelihood is approximated. The subsequent fit also removes components at a weight cutoff. With bounded data it then uses two scrambled Sobol populations of completed observations. These operations can leave a packet that assigns zero weight to a component with appreciable joint probability. This follow-up measures the probability of **absent discrete labels** in the 29 [reference packets](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4), conditional on each actual archived fit, population size and scramble. Register the general study before reconstructing occupied sets.

Known controls include the [point-only retained masses](../../enco-tail/point-wedges.csv), [Pirehueico decomposition](../../enco-tilt/pirehueico.md) and [archive first-stage study](field/). Pirehueico's independent trivariate calculation estimates 0.892557 of the probability in 1,969 sampled components. This motivates the question. Its outcome is already known. The new experiment uses the archived packets, a separate identity reconstruction and new simulation streams.

## Estimand

Let $P$ be the discrete posterior under the complete 225,792-component Gaussian model with the original measured beds, fitted minima at their reported values, and **joint** upper-limit and interval likelihood. Use the original coordinates, measurement errors, continuation, vent, priors, wrapped geometry, spatial dependence and $10^{-9}$ reading regularization. Do not add the $10^{-11}$ proposal adjustment to this target. Use the [candidate-enabled numerical snapshot](../RUNS.md) with local-direction and its recorded crosswind-polar fallback, as in the [first-stage audit](FIELD.md). The original archived packets were produced at the earlier revision. Require the original survey, packet and metadata hashes and check the geometry against the packet.

Write $Q$ for the discrete identity distribution of the archived mixture **before** its small illustration bank or subsequent volume simulations. Let $S$ contain identities with strictly positive stored weight. The target is

$$
\delta=P(S^\mathrm{c})\le\sup_A |P(A)-Q(A)|.
$$

The inequality follows by taking $A=S^\mathrm{c}$. It gives a lower bound on total variation of the two **discrete label distributions**. It is neither a lower bound nor an upper bound on errors in thickness, isopachs or volume. Different labels can produce similar or identical fields. Even an unbiased sampler can miss many labels at finite draw counts. This design does not estimate the typical loss across new scrambles, or the separate contributions of the weight cutoff and sampling in the bounded cases.

Use the following nested labels, with each occupied set projected separately.

1. **Full component.** Retain all four source scales, four amplitude and angular power pairs, four noise levels, four archive covariance choices and 882 mean shapes. In native order the index is $882g+j$ with $g=0,\dots,255$ the covariance group and $j=0,\dots,881$ the mean shape index.
2. **Regional prior.** Retain scale, amplitude, angular power and mean shape. Drop the noise and archive covariance indices. When eccentricity is zero the three dilution blocks have exactly the same spatial mean for a given reach. Merge these three mean indices. Verify this equality on the training sites. These labels group common regional priors even when their posterior coefficients differ.
3. **Transport.** Further drop the amplitude and angular power. This leaves scale, reach, eccentricity, bearing and dilution, with the same isotropic collapse.

Report the number of occupied full labels in each population and in their union, and the total number of positive weights. For a bounded packet the two 4,096-row populations yield at most 8,192 full labels. For point data all retained components are stored directly. Record how much probability at minimum must be missing at that many slots, even with an optimal choice of labels. For nonnegative per-component evidence upper bounds $u_i$ and a simultaneous lower limit $L$ on total evidence, the sum of the largest $N$ upper bounds divided by $L$ bounds the probability of any $N$ identities from above. Subtract from one and truncate at zero. Use zero if $L=0$. Evaluate at the number of positive slots and at the actual count of distinct full labels. For point data use the actual unnormalized probabilities, so this capacity check is exact.

## Recovering covariance identities

The [portable packet](../../../../src/empirical_isopach/models/wrapped_angular/packet.py) stores the source scale, amplitude, angular power and mean shape. It also stores the coefficient covariance for each occupied group. For a fixed design $B$, reconstruct all 16 candidate noise and archive choices. With complete reading covariance $K$ compute

$$
C=I-B^\mathsf{T}K^{-1}B,\qquad H=B^\mathsf{T}K^{-1}.
$$

Use the same Cholesky expression as the archived coefficient update. Verify the covariance against the direct expression with $H$ within $10^{-8}$ per entry. Report any pairs whose reconstructed $C$ agree within $10^{-9}$ in maximum absolute entry. Also count the subset with $H$ agreeing within $10^{-9}$. The latter can give indistinguishable coefficient laws at common completed readings and mean shape. These checks address numerical distinguishability of covariance labels. They cannot prove that other labels are field-distinguishable.

Match a packet group only to candidates of its design whose $C$ agrees within $10^{-9}$ per entry and whose original first selection includes all of that group's recorded mean indices. Check the [reconstructed first selection](FIELD.md) against the reported count and retained product weight, with absolute mass tolerance $10^{-10}$. The packet group order is an increasing subsequence of native covariance group order. Within each design enumerate **all** strictly increasing compatible assignments. Never resolve near-equality by choosing the closest covariance. An empty assignment set is an identity failure. Save the compatible candidates, assignment counts, best discrepancies and any ambiguity.

For a unique assignment verify every positive identity against the first selection. Within each bounded sample, use the first Sobol coordinate with the original dimension, seeds and power to recover the order of proposals. The pre-screen log scores in that order should be nonincreasing to $10^{-7}$, since the subsequent weight filter takes a subsequence of this ranking. With point data check the analogous stored order. Count every failed ordering check. For Pirehueico compare the SHA-256 of the complete zero-based group and shape assignments in little-endian signed 64-bit integers with the [independent reconstruction](../../enco-tilt/pirehueico-checks.json).

If more than one assignment is compatible, use the intersection $S_-$ and union $S_+$ of full occupied sets. Then $P(S_+^\mathrm{c})\le\delta\le P(S_-^\mathrm{c})$. The coarser labels are explicit in every packet and do not depend on the recovered assignment. Record an unavailable ordering check for unresolved identities. Keep all ambiguous cases and never present their full-label point estimate as identified.

## Joint evidence and simultaneous simulation control

Use five disjoint categories in the full component space, crossed with first selection membership. In order these are $S_-$, $S_+\setminus S_-$, other components with an occupied regional label, remaining components with an occupied transport label, and all components without an occupied transport label. The nesting makes every target a union of categories. Use the category number 0–4 for selected components and add five for components outside the first selection. Empty categories have zero mass.

For point surveys sum exact Gaussian probabilities. Separately reconstruct the strict $10^{-8}$ cutoff after renormalizing inside the first selection. Require the resulting set between $S_-$ and $S_+$, its size equal to the number of positive stored components and the reported retained count, its mass within $10^{-10}$ of the point-only reference, and its sorted renormalized probabilities within $10^{-9}$ absolute of packet weights.

For the 22 bounded surveys use the [tested tilted proposals and envelopes](TILT.md). Within every nonempty stratum draw one independent variate per equal-probability bin in the distribution proportional to point evidence times event envelope. Use 8,192 bins and native component order. Generate fresh uniform event variates for each sampled component in increasing group order. Use PCG64 with SeedSequence entropy [1570397, zero-based alphabetical index among all 29 surveys, stratum number]. No old simulation ratio or archived Sobol completion contributes to the new evidence estimate.

For stratum $a$ let $U_a$ be the sum of its evidence envelopes. The mean $\bar Y_a$ of the simulated ratios in $[0,1]$ estimates exact stratum evidence divided by $U_a$. Apply the [bounded-variable Chernoff inversion](TILT.md) to each mean with penalty $\log(2\times22\times10/0.05)$. Multiply each endpoint by $U_a$. For the probability of any specified union of strata take its total lower evidence divided by that lower evidence plus the complementary upper evidence. Reverse the endpoints for the upper limit. Use the vacuous limit if a denominator vanishes. These intervals and the capacity limits share one 95% simultaneous event under ideal independent random variables, valid envelopes and exact arithmetic. This event is separate from every previous simulation study. The frozen archived packet determines strata before this fresh randomization.

Preserve the stratum envelopes, category assignments, simulated indices and log ratios. Check all sampled ratios against one, log underflows and sampling failures, and require nested missing-probability limits across the three label resolutions. Use the same 20 ppm comparison as the first screen and also compare with 0.025, the probability in one nominal 95% interval tail. These are descriptive probability scales. Neither determines a volume quantile error.

## Independent checks and limitations

* Compare the new first-stage probability ranges with the five low-dimensional checks in the [archive study](field/). Compare Pirehueico's full missing probability with one minus the independently estimated sampled mass and retain its analytic enclosure separately. Record overlap with the earlier first-stage ranges for all 29 surveys. Disagreement between independent Monte Carlo intervals is possible. Investigate any discrepant case before interpretation.
* Test near-duplicate covariance assignments, order restrictions, collapsed isotropic aliases, empty and extreme strata, capacities and simultaneous probability aggregation on small deterministic examples. Check that all row indices occur exactly once in the archived group listing, that probabilities are finite, nonnegative and normalized within $10^{-10}$, and that positive labels cannot outnumber retained proposal components.
* Keep any identity, numerical or control failure visible and withhold the affected interpretation. The committed simulation summaries should be reconstructible from saved strata and ratios. A fresh full run is required to reconstruct matching matrices, memberships and proposal bounds. Distinguish binary arithmetic and historical software reproducibility from the ideal probability argument.
