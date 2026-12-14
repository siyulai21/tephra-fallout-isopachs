# Independent checks of the event probabilities

These checks follow the [first experiment](PLAN.md). Its results, including large losses for repeated readings of the fork, motivated the checks. Retain its selections, quadrature and reported thresholds. Use the same survey and engine editions.

## Archived low-dimensional events

Compare every component of Hudson, Askja, Huilo and Satsuma in all three modes with the separate [finite-box calculation](../../../../benchmarks/wrapped_angular/enco_censored.py). This adds the two alternative modes to each single-event case. Check the point log weights up to the shared $-n\log(2\pi)/2$ constant for $n$ point observations. Check the individual joint log probability against both enclosing bounds, and the log probability averaged over the normalized point weights against the [archived finite-box results](../../enco-censored/bounded-surveys.csv). Integrate bivariate cases at order 128, the passing order of the original study. Count violations exceeding $10^{-7}$ in log mass and investigate any such discrepancies, including for negligible components.

## Synthetic upper-limit clusters

Use the 48 conditional cluster cases at their fitted correlations, with the same one-coordinate geometry as in the original experiment. Compare the finite box with a separate integral bracket. In a group of $m$ standardized upper events with common limit $a$ and correlation $\rho$, use the Gaussian covariance $(1-\rho)I+\rho\boldsymbol 1\boldsymbol 1^\mathsf T$ for the box. For the integral bracket use

$$
f(u)=\Phi\left(\frac{a-\sqrt{\rho}\Phi^{-1}(u)}{\sqrt{1-\rho}}\right)^m.
$$

This function decreases in $u$. Thus left and right endpoint sums on any partition of $[0,1]$ bound its integral from above and below. Take the positive endpoints from $10^{-12}$ through 1 with a constant ratio no greater than 1.005. Use 1 and 0 as bounds on the first subinterval. To limit work, components with normalized point weight below $10^{-12}/225792$ may take the trivial probability bounds 0 and 1, keeping their full possible contribution to the aggregate.

Let the omitted joint point-weighted mass lie in $[l_O,h_O]$ and the selected mass in $[l_S,h_S]$. Then the loss lies in

$$
\left[\frac{l_O}{l_O+h_S},\frac{h_O}{h_O+l_S}\right].
$$

Check the original point estimate of loss against both brackets. Record how often the brackets alone separate loss from $10^{-5}$ and $2\cdot10^{-5}$. These analytic inequalities are evaluated in ordinary floating point. They do not certify rounding error.
