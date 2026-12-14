# Does restricting the exact joint law to sampled labels explain a volume discrepancy at Huilo?

[Starting discrepancy](../enco-tilt/README.md#a-discrepancy-at-huilo) · [Independent label protocol](../calibration/screen/OCCUPANCY.md) · [Earlier decomposition](../enco-tilt/pirehueico-design.md) · [Disk enclosures](../enco-envelope/design.md)

## Development comparison

With the original crosswind polar transport, the full Huilo joint model has an [expected-volume lower bound](../enco-tilt/bounds.csv) above 15,349 km³. The archived regional mixture gives about 3.885 km³ under two [positive disk quadratures](../enco-tail/posterior-tails.csv). Their component populations, treatment of latent readings and spatial calculations differ. A discrepancy can remain even if the omitted labels carry little joint probability. Determine whether changing **only the allowed labels**, with exact event conditioning on both sides, suffices to separate the continuous expectations. Also bound the continuous expectation of the archived mixture itself.

Use Sakurajima Satsuma as a second case and retain the comparison even if it is inconclusive. Its previous sector floor of about 0.372 km³ is below its archived grid results near 13.08 km³. These are the two historical surveys with exactly two bounded readings. The joint Gaussian event has an independent one-dimensional reduction in both cases.

Use the [historical edition 61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Require the following SHA-256 digests, recorded vents, training rows, continuation and wrapped basis. Preserve each observation error, spatial covariance, the $10^{-9}$ reading variance addition and the full 225,792-component prior. Follow the historical fitting convention, including the five Satsuma reported minima treated as endpoint measurements. Huilo has 35 point readings, one upper limit and one finite interval. Satsuma has 55 point readings and two upper limits. No proposal regularization enters the target exact law.

| Survey | Fitting file | Archived posterior |
|---|---|---|
| mocho-huilo | c55fbe30fd7dfaf456b6d2806b54431a97af37c5b130a024dd52c8de7ef87290 | 14e00ad52f22795735e2fd5c5237bc4625aa3089209f7887c7b1531f1ea432e7 |
| sakurajima-satsuma | 05995867ad4e2cc3478724eda7120afa776ad728e9a04e68c03ef7cc9456a293 | ea9027d627487cf8a30dae0fa6d1dc3559445d44de4873185ddbb01be2b0f3f5 |

## Fix the label sets, then condition anew

A label is the native pair of covariance group index and transport shape index. Reconstruct the exact identities of the original first selection, the subsequent proposal probability cutoff at $10^{-8}$ within that prefix, and the positive occupied labels from the two scrambled Sobol populations. Verify the orders, conditional coefficient means and covariances, weights, screen sizes and drawing assignments against the packet following the [three-interval reconstruction](../../../benchmarks/wrapped_angular/enco_pirehueico.py). Keep the SHA-256 digest of native zero-based assignments in stored order, with each pair written as two little-endian signed 64-bit integers, for independent comparison. Explicitly count zero stored weights and exclude any zero-only labels from positive occupancy. Use all posterior rows before any illustration or volume draws. A failure of identity stops interpretation for that case.

Partition the prior into four disjoint sets according to the first exclusion, respectively outside the prefix, below or at the proposal weight cutoff, passing the cutoff but absent from positive occupancy, and occupied. Retain empty sets. Also use four nested populations $G$, respectively complete, first prefix, after both proposal screens, and occupied. Proposal weights and draws only determine membership in these populations.

Condition on the point readings in every component. Write $a_i$ for the prior times the point likelihood, $A$ for the joint observation event, $P_i$ for the remaining Gaussian law, $p_i=P_i(A)$, and $V$ for continuous regional volume. Recalculate

$$
Z_G=\sum_{i\in G}a_i p_i,\qquad
E_G[V]=\frac{\sum_{i\in G}a_i E_i[V\mathbf1_A]}{Z_G}.
$$

Even for occupied labels this uses the full **joint** event and its own normalizing constant. Multiple archived draws never multiply a component's evidence in this calculation. Keep the archived Gaussian mixture with its actual completed coefficients and stored weights as a separate fifth law.

## Deterministic event brackets

Standardize the two Gaussian readings in each component. Write the event as $l<X<h$ and $Y<b$ with correlation $\rho$. Put the interval first if one exists. With two upper limits put the smaller standardized upper endpoint first, with first-coordinate tie break. If $l>0$ reflect $X$ and change the sign of $\rho$. Let $A_1=\Phi(h)-\Phi(l)>0$ and

$$
z(t)=\Phi^{-1}((1-t)\Phi(l)+t\Phi(h)),\qquad
f(t)=\Phi\left(\frac{b-\rho z(t)}{\sqrt{1-\rho^2}}\right).
$$

Then $p_i=A_1\int_0^1 f(t)\,dt$. Use one-sided limits at infinite endpoints and the constant $\Phi(b)$ when $\rho=0$. Monotonicity gives lower and upper sums from the lesser and greater endpoint values in each of 64 then 256 equal subintervals. The exact gap is $A_1|f(1)-f(0)|/n$ on an $n$-interval grid. Use log probabilities and a log-domain normal inverse for very small quantiles. Check nesting, and compare sums with the [independent calibration quadrature](../../../benchmarks/wrapped_angular/calibration_events.py) at order 128, retaining any disagreement for investigation. Report both grids, use the finer brackets for conclusions. No quadrature estimate substitutes for a bound.

Use upper denominators in expectation lower bounds and lower denominators in upper bounds. For disjoint labels $B$ and complement $D$ the posterior mass lies in
$[Z_B^-/(Z_B^-+Z_D^+),Z_B^+/(Z_B^++Z_D^-)]$.
Report the two-stage and final probabilities of exclusion as well as the four category masses.

## Continuous-volume controls

Repeat the 256-subdivision [tilted sector floors](../enco-tilt/design.md) with identical angular choices. Verify the published lower bound using the earlier denominator before replacing it. Retain the contributions of each category to the full expectation floor, leading label and sector, and floors for every restricted exact law. Compare previous and current denominator allowances explicitly.

Bound the original whole-disk expectation from above on the 512- and 2,048-cell meshes of the [disk study](../enco-envelope/design.md) for each of the three restricted populations and the stored Gaussian mixture. Keep the inner continuation edge and the complete equal-area disk. At a given scale and shape obtain an upper log transport $M^+$ for the original model by adding the constant log planar amplification back to the normalized upper. This does not change any training mean, prior or component weight.

For exact event conditioning, after conditioning only on the point readings, write the log field as $M+w^\top\beta$ with $\beta\sim N(m,C)$ and $0\preceq C\preceq I$. Let $Y$ now denote the pair of bounded readings jointly with this field, $Y\sim N(\mu,HH^\top)$, and $D=\operatorname{Cov}(Y,\beta)=HT$ in the [tilt notation](../enco-tilt/design.md). Gaussian exponential tilting gives

$$
E_i[\exp(M+w^\top\beta)\mathbf1_A]
=\exp(M+w^\top m+w^\top Cw/2)\Pr\{N(\mu+Dw,HH^\top)\in A\}.
$$

With the previous basis box $|w-c|\le d$, enclose the exponent by
$M^+ +c^\top m+d^\top|m|+c^\top Cc/2+d^\top|Cc|+d^\top d/2$.
The shifted mean lies between $\mu+Dc-|D|d$ and $\mu+Dc+|D|d$. For an upper limit its one-dimensional probability is largest at the lowest allowed mean. For a finite interval the maximum occurs at the interval midpoint clipped into the allowed mean range. Take the smaller of the two marginal probability ceilings. This is valid for arbitrary dependence between the two readings. Sum the resulting upper contributions over cell areas converted from cm·km² to km³, multiply by $a_i$, then divide by the appropriate $Z_G^-$. For the stored Gaussian components omit the event factor and use their own posterior moments and original normalized weights directly. No finite observation completion is reused in the exact-law numerator or denominator.

Compare the full floor with each restricted upper and the stored-law upper. Also compare earlier nested populations with later ones and the occupied-law floor with the stored-law upper. A strict separation establishes an ordering for those **mathematical laws**. Overlap is inconclusive. In particular a full floor above the occupied upper isolates an effect of removing labels while keeping the exact conditioning law fixed. It cannot establish an exclusive cause of the packet discrepancy, typical behavior over other draws, geological truth, map quality or a need to discard an observation. No fit, packet or catalogue estimate changes.

## Checks

* Compare the 1D brackets on independent, positively and negatively correlated synthetic events, an exact orthant probability, a reflected interval and a far-tail case. Verify the global joint weights, original first selection and independent probability results in both historical cases. Check positive-definite covariance and the covariance contraction for each basis-box upper.
* Test the original **unconditioned** zero-drift isotropic kernel with a shared lognormal multiplier against its analytic finite-disk integral. Test nonzero advection and all three dilution branches against production transport on independent interior, vent, seam and antipodal points. Compare disk areas, both resolutions, and archived expectation ceilings to both earlier archived quadratures. A point quadrature is a diagnostic, with no general ordering theorem.
* Compare the tilted-event calculation against positive quadrature on a manufactured correlated two-reading example for both interval types. Test basis perturbations and arbitrary compatible event cross-covariances. Test repeated occupied labels, excluded mass, zero-weight draws and empty categories.
* Use the previous packet tolerances of $10^{-12}$ absolute plus $10^{-10}$ relative for weights, $10^{-9}$ absolute and relative for coefficient means and $10^{-10}$ for covariance. Investigate bracket or control discrepancies above $10^{-7}$ in finite log probabilities, $10^{-8}$ in aggregate probabilities or $10^{-8}$ in log integrals. Distinguish rounding of published CSVs, direct quadrature errors and changes in label identity. Inequalities hold in real arithmetic and are evaluated with floating-point approximations.
