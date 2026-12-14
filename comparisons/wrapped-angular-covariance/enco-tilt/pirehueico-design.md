# Where can Pirehueico's expected volume enter?

[Prior tilt design](design.md) · [Original fitting convention](../../../docs/methods/reported-minimum-fitting.md) · [Archived study](../enco-tail/README.md)

**Reason for this follow-up.** The initial 256-cell calculation under the original Pirehueico model gave a lower bound near 51,319 km³ for the full posterior expectation. The earlier estimate for the retained, sampled model on the finer archive grid was about 3,314 km³. This post hoc development test examines mechanisms for their disagreement. It cannot validate a method on an independent eruption.

## Keep the comparisons matched

Use the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4), original crosswind polar continuation and all 30 Pirehueico observations. Preserve the one reported minimum fitted at its stated reading and the finite intervals at SD6-109 (220–239 cm), MC5-CU2 (8–12 cm) and MC5-LT (1–1.5 cm). Apply the same dependence model, observation regularizer, priors and coordinate checks as in the [joint-event calculation](../enco-censored/design.md).

Reconstruct the original screening order and shape assignments, preserving probability rank and covariance group IDs. Check against the archived counts, packet coefficients, group indices, assignments and weights. If the batched path is used to identify the subset, verify the recorded assignments against the complete corrected archive. Check any discrepancy with the original scalar conditioner before interpretation. Keep the proposal jitter and importance weights of the archived sampling algorithm separate from the joint Gaussian target used for the bounds.

Partition the 225,792 shape and covariance combinations into four disjoint categories.

1. Removed by the first screen, which uses a product of conditional marginal event probabilities.
2. Evaluated by expectation propagation and removed by the secondary component weight rule.
3. Retained but without a sampled latent field among the two sets of 4,096 importance draws.
4. Represented by at least one such draw.

For each group report the number of components, number of draws, bracket on the group's posterior probability, lower bound on its contribution to the full expectation and the leading sector term. Reproduce the original 256-cell lower bound by summing contributions under the original event denominator. Then check whether tightening the denominator changes the interpretation. Use the same 23 radial bands and five half-angles. Do not normalize each group independently to compare expected contributions.

## Independent tests

For a finite event rectangle with midpoint $q$, half widths $h$, covariance $S$, precision $P=S^{-1}$ and Gaussian mean $\mu$, write $a=P(\mu-q)$ and $F=\log f(q)+\sum_j\log(2h_j)$ for the midpoint log density times volume. Uniform Jensen gives a log probability lower bound of $F-\sum_jP_{jj} h_j^2/6$. Integrating the log-density tangent plane gives the upper bound

$$
F+\sum_j\log\frac{\sinh(a_j h_j)}{a_j h_j}.
$$

The logarithmic term vanishes at zero. Take the tighter of these bounds and the previous probability bounds in each direction. For an index set $G$ let $L_G,U_G$ denote the sums of component point likelihoods times these joint probability limits, including prior weights. Bound its posterior probability by

$$
\frac{L_G}{L_G+U_{G^c}}\ \le\ p(G\mid y,A)\ \le\ \frac{U_G}{U_G+L_{G^c}}.
$$

Independently evaluate the trivariate event likelihood using positive tensor-product Gauss–Legendre quadrature of the joint Gaussian density on the finite rectangle. Compare at orders 4 and 8. Investigate any material violation of a mathematical enclosure or change exceeding 0.1% in any aggregate group mass. Increase the order if necessary. Also compare at least the leading sector term per nonempty category with positive direct integration of the original geometry, conditional mean, covariance and tilted event probability. Independently reconstruct the conditional blocks by solving the point covariance system and taking the Schur complement.

Report timing and the effects of floating point arithmetic on these calculations. The numerical integrals are checks on the derivation and implementation. Their difference across orders is not an uncertainty interval. A category's lower bound is not its fraction of the true expectation. An expectation can be sensitive to tiny probabilities even when ordinary predictions are stable.
