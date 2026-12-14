# Sensitivity to reconstructing the opposing variances

This supplement addresses an observed reproducibility issue. The archived Satsuma continuation and the same numerical construction from its training coordinates differ in opposing variance by about $2\times10^{-13}$. The independent audit also found the same 16,368 selected components in the same order. These facts do not alone bound the shift in a complete posterior. Register this check before evaluating its bounds across the 29 [reference surveys](OCCUPANCY.md). It changes none of the earlier intervals or decision thresholds.

## Two complete laws

Fix the data, likelihood, all labels and Gaussian priors of the [joint calculation](FIELD.md), including the common $10^{-9}$ diagonal addition. Compare complete posteriors with the same projected coordinates, source, surveyed radii, directional support, mode, basis and observation law. The only change is the vector of sixteen opposing variances $U$ used in the mean function and prior branch weights. Compare the recomputation to the values stored in the original packet. Regard the two parameter vectors as fixed. Both laws use the same mathematical equations in real arithmetic. This is a sensitivity to one numerical input, with no bound on general implementation error, approximate likelihoods, omitted labels or posterior sampling.

For each bearing and each underlying shape the ordinary branch weight fraction is $1/(1+U)$ and each extra branch has fraction $U/[2(1+U)]$. Write $u\le v$ for the two values at a bearing. Let $\lambda$ be the maximum absolute log weight change over all bearings and branches. The two relevant magnitudes are

$$
\log\!\left(1+\frac{v-u}{1+u}\right),\qquad
\log\!\left(1+\frac{v-u}{u(1+v)}\right).
$$

Omit the second when $u=v=0$. If $u=0<v$, withhold the bound for this survey. The support of positive labels must agree.

Only one cubic dilution term depends on $U$, in all three branches. Its dependence in natural log cm is $-3\log(1+U H c(1-c)(h/2)^3)$, where $H=e/(1-e)\le49$, $0\le c\le1$ and $0\le h\le2$. Therefore a common label and common regional coefficients give log thicknesses differing everywhere by at most

$$
b=\tfrac34\,49\max_a |U_a'-U_a| .
$$

This is a uniform bound at training sites, at future locations and on the log of any integral of positive thickness over a common fixed set of positive area. The latter follows by exponentiating the pointwise bound before integrating.

## A likelihood ratio argument with exact and censored observations

Include in the state the component label, Gaussian regional coefficients, any shared local bed effects and the complete log readings at bounded sites. The exact readings remain fixed. Do not include the independent measurement-error realizations in the state. Before generating readings the laws of the coefficients and local effects conditional on the label are common. Conditional on the label, coefficients and local effects the readings have independent normal errors of standard deviation at least $\nu=0.3/\sqrt 2$ in log cm, even with repeated positions. Keep each sensor error and the diagonal term. Let $n$ be the number of rows, $m$ the number of exact readings and $M=(2\pi\nu^2)^{-m/2}$.

Let $P$ denote the joint measure after incorporating the exact reading densities divided by $M$, before imposing any bounded observation. Its total mass is at most one. It includes the full conditional probability law of the readings that will be restricted to their reported ranges. Let $A$ be their observed event, $p=P(A)>0$, and let $Q$ be the corresponding alternative measure with the same normalization. The normalized restrictions $P_A,Q_A$ are the two complete conditional laws.

At a common state, let $\delta$ be the vector of changed reading means minus the original means, divided by their original conditional standard deviations. Thus $\|\delta\|\le d=\sqrt n\,b/\nu$. Write $Z$ for all original standardized reading residuals, including fixed exact readings evaluated at the current coefficients and local effects. The likelihood ratio, including the prior change $|w|\le\lambda$ in log units, is

$$
\frac{dQ}{dP}=\exp\{w+G-\|\delta\|^2/2\},\qquad G=\delta^\mathsf T Z .
$$

For every real $s$, $\int\exp(sG)\,dP\le\exp(s^2d^2/2)$. Indeed condition on the label and latent effects. Each bounded-site standardized noise, **before conditioning on its report**, gives its normal moment generating function. For an exact reading use $\exp(-Z_i^2/2+s\delta_i Z_i)\le\exp(s^2\delta_i^2/2)$. The remaining ratio of normal density constants to $M$ is at most one. Integrate over the common conditional priors and original label probabilities.

Consequently for every event $B$ with $x=P(B)>0$, writing $a(x)=\sqrt{-2\log x}$,

$$
\exp(-\lambda-d^2/2-d a(x))\ \le\ \frac{Q(B)}{P(B)}
\ \le\ \exp(\lambda+d a(x)).
$$

For the lower inequality Jensen gives $E_P[G\mid B]\ge -s d^2/2+\log(x)/s$ for $s>0$, and optimizing gives $-d a(x)$. Apply Jensen again to the log likelihood ratio. For the upper inequality, when $a(x)\ge d>0$, Hölder with exponent $s=a(x)/d$ bounds $\int_B e^G\,dP$ by $x^{1-1/s}e^{s d^2/2}$. At equality use $s=1$ directly. When $a(x)<d$, use $Q(B)\le1$. Treat $d=0$ or $x=1$ by the direct bound or continuity.

For any conditional event of original probability $z>0$, compare the lower bound at $x=pz$ to the upper bound at $x=p$. The decrease in its normalized probability is at most

$$
z\left[2\lambda+d^2/2+2d a(p)+d\sqrt{-2\log z}\right].
$$

This uses $a(pz)\le a(p)+a(z)$ and $1-e^{-y}\le y$ for $y\ge0$. The maximum of $z\sqrt{-2\log z}$ is $1/\sqrt{\mathrm e}$. Taking the supremum over events bounds total variation of the complete conditional states, hence also their label probabilities, by

$$
\Delta=\min\left(1,\ 2\lambda+d^2/2+2d a(p)+d/\sqrt{\mathrm e}\right).
$$

The state comparison treats coefficients and latent readings as the observables. It does **not** imply the same upper bound on total variation of the laws of entire fields, since the mapping from latent state to field also changes.

## Converting the bound to a fixed CDF comparison

Condition under the original law on everything in the state except the independent, spatially constant intercept. This intercept has prior variance 16. Completed readings give it conditional Gaussian variance $\left(1/16+\sum_i\sigma_i^{-2}\right)^{-1}\ge s_0^2=(1/16+n/\nu^2)^{-1}$. Both latent log thickness at a specified location and the log of a fixed-area bulk volume are the intercept plus a known constant at this conditioning level.

The two functions of the same state differ by at most $b$. At a given threshold a one-sided CDF difference from this change alone is at most the probability assigned by the original law to a log interval of length $b$. This is at most $b/(s_0\sqrt{2\pi})$ by the Gaussian density ceiling and averaging. Changing the state law costs at most $\Delta$ more. Thus report the common CDF bound $\min(1,\Delta+b/(s_0\sqrt{2\pi}))$. This says nothing about quantile shifts on a nearly flat CDF, expectations of unbounded functionals or the integral of a pointwise median.

## Lower bound for the common evidence scale

Use one prior label with scale 192 km, reach 10,000 km, zero eccentricity, ordinary dilution, amplitude 1, angular power 2, noise 1.4 and no shared bed effect. The label has prior mass at least $1/(4^3\cdot2\cdot24\cdot2)=1/6144$, including the minimum ordinary branch mass. Let $\mu,K$ be its mean and unconditional reading covariance. Its smallest eigenvalue is at least $1.4^2$ and $\det K\le\prod_i K_{ii}$.

Use the exact reading for each point row, the full finite interval for each interval constraint, one log unit immediately below each upper threshold or immediately above each lower threshold. Let $W$ be the product of the positive box widths over bounded rows, and $r_i$ the larger absolute difference of an endpoint from $\mu_i$ on each row. The Gaussian density over this box gives

$$
\log p\ \ge\ -\log(6144)-\log M+\log W
-\frac12\sum_i\left[\log(2\pi K_{ii})+r_i^2/1.4^2\right] .
$$

The diagonal is obtained directly from squared row norms, including the intercept and known sensor and independent variances. There is no new fit or simulation.

## Checks

* Recover all 29 archived packet geometries and the original training inputs with the signed protocol, survey, packet and metadata digests. Require exact equality of the stored and recomputed axes, training radius, support and effective mode. Record mismatches and withhold affected bounds. Report the largest opposing variance, log prior and actual prior differences, changes in zero weights, the prior total variation, evidence lower bound and both posterior limits. Keep all zero differences.
* Compare the log prior ratios against the complete shape array and the independent formula above. Test the uniform log-mean perturbation on all branches and source scales at manufactured coordinates. On synthetic problems with known Gaussian answers check the subevent inequalities, a strictly positive common density bound, ordinary and interval reports, repeated coordinates, and the intercept CDF comparison. Test empty changes and a mismatch of positive prior support explicitly. Preserve failures.
* Compute in binary64. The inequalities apply in real arithmetic, with no directed rounding claim. These deterministic sensitivities are separate from the earlier simultaneous simulation events. They compare the underlying, complete conditional laws. Do not attribute differences in packet weights, occupancy or finite-sample forecasts solely to this perturbation.
