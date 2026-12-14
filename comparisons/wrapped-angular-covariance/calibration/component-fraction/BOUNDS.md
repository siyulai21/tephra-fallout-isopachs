# Shared unknown component fraction, continuous interpolation and proposal

[Registered experiment](PLAN.md) · [Earlier predictive comparison](../campanian/README.md)

## Likelihood, support and observables

Condition on one historical geometry, its archive policy, fixed point and bounded rows, positive component labels $\theta$, and one held-out one-bed log-thickness target at a time. Let $z$ have a one at each exact row whose reported partial layer is modelled as a common fraction $c$ of a total. The other rows, including bounded reports and the held-out target, have a zero. Assume $1/4\le c\le1$ and write $u=-\log c$ so $u\in[0,\log4]$. This interval is a stress range. There is no source-based assertion that it contains the true fraction.

Use the same measurement-error model on the log component as on a total. Within a label the observed complete vector would have law $\mathcal N(\mu-u z,K)$, with $K$ independent of $u$. Reading a component therefore conditions the total log thickness at that row on the reported log component **plus** $u$. Conversion of a log density to a thickness density contributes a factor $1/y$ fixed by the reported component, independent of $u$. Nothing in this calculation treats the other reported minima as unbiased totals. They remain point likelihoods at the archived values solely to isolate this change. The change presupposes that the fraction multiplies the entire observed lognormal thickness at these rows after the spatial and bed-level variations. Different units with different spatial processes or preservation need another model.

For the training likelihood, let $Z(u)$ be the full weighted evidence after integrating bounded readings over their fixed rectangular event. For one target let $N(u)$ be the same evidence jointly with the held-out total being at least the reported threshold, and $M(u)$ with the complementary event. Then $N+M=Z$ and $p(u)=N(u)/Z(u)$ is its one-bed exceedance probability. No held-out value enters $Z$. The likelihood of training readings and one test value at fixed $u$ is nonsingular because the independent noise is positive even at coincident locations. Every nonempty reading box and test half-line has positive probability, and the continuous predictive law has no threshold tie.

## A continuous guarantee from fixed shifts

Choose one constant $B$ at least as large as every $z^\mathsf{T}K^{-1}z$ for the training likelihood and its augmentation by one target. Since adding the target and a zero entry can only increase this quadratic form, its training-only version need not be used for the largest constant. In particular $K\succeq\nu^2 I$ implies $B=25/.045$ is valid for the 25 selections.

The intercept adds a common stronger bound. Under both joint and training-only likelihoods $K\succeq\nu^2 I+16\mathbf 1\mathbf 1^\mathsf{T}$ because the first basis column is four, and all remaining variance terms are positive semidefinite. Take $\nu^2=0.045$ for the smallest possible independent variance, $m=25$ selected rows and $n=131$ reports including the held-out one. Inverting the rank-one addition yields the primary constant
$$
B=\frac{1}{\nu^2}\left(m-\frac{m^2}{n+\nu^2/16}\right).
$$
For the training-only case $n=130$ would give a smaller value. Retain the original $25/.045$ calculation as well.

For a fixed label and fixed completed readings the log density has second derivative $-z^\mathsf{T}K^{-1}z$ in $u$. Multiplying the density by $\exp(Bu^2/2)$ makes it log-convex. Integration over a common event preserves log-convexity by Hölder's inequality, and so does the sum over positively weighted labels. Thus for $W\in\{N,M,Z\}$,

$$
H_W(u)=\log W(u)+\tfrac12 B u^2
$$

is convex and finite. The augmentation cancels in $H_N-H_Z=\log p$. Convexity of $H_N$ or $H_Z$ separately does not assert monotonicity of the ratio.

Let $u_i=i\Delta$ on a finite equally spaced grid. Use simultaneous lower and upper brackets $L_{W,i}\le H_W(u_i)\le U_{W,i}$. For $t\in[0,1]$ and $u=(1-t)u_i+t u_{i+1}$,

$$
\begin{aligned}
H_W(u)&\le (1-t)U_{W,i}+tU_{W,i+1},\\
H_W(u)&\ge\max\{(1+t)L_{W,i}-tU_{W,i-1},
        (2-t)L_{W,i+1}-(1-t)U_{W,i+2}\}.
\end{aligned}
$$

Only include lower terms with available neighbouring indices. Each lower term follows by expressing a node as a convex combination of the point of interest and the farther node. At least three grid points are needed. Convert zero numerical lower bounds to negative infinity, discarding that lower term, and retain an unresolved outcome if all are absent. Evaluate the upper limit of $\log(N/Z)$ as the minimum of one or two affine upper functions. Its maximum occurs at an endpoint or an in-range intersection. The lower limit uses the maximum of one or two affine lower functions and the same finite candidate rule. Clamp probabilities by the trivial unit interval. Perform both calculations with $M/Z$ as a separate check and intersect the complementary bounds. Empty intersections at a node or in a cell abort inference. Use exact analytical event ordering when checking the corners. Floating-point guards must cover logarithms and nearly parallel lines before using strict thresholds.

The posterior prediction under any prior $\pi$ supported in the interval, independent of the labels and all unobserved quantities, is
$\int N(u)\,\pi(du)/\int Z(u)\,\pi(du)$. Its weights on fixed-$u$ predictions are proportional to $Z(u)\pi(du)$, hence nonnegative and normalized. A result uniform over $u$ holds under all these priors, even point masses. Different local $c_i$ or a prior correlated with the total field need not respect the result. A failure to separate the strict cutoff says nothing about whether a reversal occurs. Two direct pointwise forecasts on opposite sides with simultaneous uncertainty protection would establish a possible reversal.

## One label proposal across all fixed shifts

Condition on the exact training points, within a fixed label, before handling the event $A$. The law of the remaining bounded reports is $\mathcal N(a_*+r(u-u_*),S)$, using $u_*=\log2$. The covariance and direction $r$ are unchanged across shape labels within a covariance group. In fact $r=K_{EP}K_{PP}^{-1}z_P$ with $P$ denoting the point rows and $E$ the bounded ones here. The point density and centre $a_*$ generally depend on the shape. Write $S=LL^\mathsf{T}$ with positive lower-triangular factor. When $h=\|L^{-1}r\|>0$ use $e=L^{-1}r/h$, $b=h(u-u_*)$ and $v=e^\mathsf{T}L^{-1}(y-a_*)$. Take the same broadened Gaussian
$\mathcal N(a_*,S')$ for all shifts, with $S'=L(I+x ee^\mathsf{T})L^\mathsf{T}$ for $x>0$. The ordinary density at $u$ divided by the broadened density is

$$
C(u)
\exp\left[-\frac12\left(\sqrt{\frac{x}{1+x}}\,v
  -\sqrt{\frac{1+x}{x}}\,b\right)^2\right],\qquad
C(u)=\sqrt{1+x}\exp(b^2/(2x)).
$$

This follows by splitting the whitened density along $e$ and its orthogonal complement. Only a univariate Gaussian ratio changes. To minimize the largest multiplicative constant choose $q=h^2(\log 2)^2$ and $x=(q+\sqrt{q^2+4q})/2$, the positive solution of $x^2=q(1+x)$. At $h=0$ set $S'=S$ and use constant and remainder one. The same formula supports a fixed, common event ordering when rebuilding the lower-triangular factor of $S'$.

For each label obtain an envelope $E_\theta$ and a normalized proposal on the bounded event for its broadened Gaussian. The established sequential tilted proposal gives $f'_\theta(y)1_A(y)=E_\theta q_\theta(y)\rho'_\theta(y)$ with $\rho'\in[0,1]$. At each $u$ sample the label with weight proportional to
$\pi_\theta f_{\theta,\mathrm{point}}(u) C_\theta(u)E_\theta$. Write $A_0(u)$ for the sum of these positive weights. Draw $y$ using that label's broadened proposal. Multiply $\rho'$ by the square-exponential factor from the density ratio. The product $\rho\in[0,1]$ has expectation $Z(u)/A_0(u)$. For the ordinary conditional Gaussian test event probability $p_{\theta,u,y}$ after fixing the **actual** completed vector $y$, $\rho p_{\theta,u,y}$ has expectation $N(u)/A_0(u)$. The conditional test law must use the original $K$ and $S$. The broadened law affects proposal draws only. Recover the normalized probability and the unnormalized log evidence separately. Failing to preserve the relative normalizers $A_0(u)$ across shifts invalidates interpolation.

Uniform CDF-bin pairing and a familywise error budget across nodes and observables can give simultaneous random bounds. Protect each $Z/A_0$ and all 21 probabilities $p$ as ratios of means, multiplying by the known $A_0$ after inversion. For $Z/A_0$ use a constant denominator one and numerator $\rho$. For $p$ use $\rho$ as denominator and $\rho p_{\theta,u,y}$ as numerator. At each node use the same samples in all comparisons and derive the complementary bounds by subtraction. Require independence across duplicate draws within each equal-measure stratum and across strata at each node. No independence across comparisons or shifts is required with a union bound. The joint interpolation theorem is conditional on the exact simultaneous inequalities. Selecting checks after using random outcomes or calling them independently replicated over sites is unwarranted.
