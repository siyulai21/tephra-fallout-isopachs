# Testing hidden volume in surveys with bounded observations

[Point-survey derivation](../enco-tail/methods.md) · [Fixed 29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) · [Observation convention](../../../docs/methods/reported-minimum-fitting.md)

This design precedes the bounded-survey calculations. The point-survey investigation found extreme expectations driven by tiny posterior weights. The retained posterior of a survey with upper or interval limits also approximates a continuous latent distribution with a finite weighted sample. Check whether a lower bound can expose a problem without relying on that approximation or either production screen.

## Scope and assumptions

Start with Pirehueico and Sakurajima Bunmei, selected because the existing retained-posterior audit raised concerns. Extend to the other surveys with at most eight bounded observations, covering Hudson, Askja, Sakurajima Satsuma, Huilo, Neltume and Sakurajima An-ei. Reproduce spot checks from the seven point-likelihood controls. A survey with many bounds has a harder probability calculation. An uninformative lower bound is an inconclusive result. Keep this as development evidence throughout.

Use the archived fitting inputs, accepted row IDs, source locations, log units, all-bearing polar transport, local directional support where active, and weighted prior across all 225,792 discrete components. Fit reported lower-only minima as observed at the stated value, following the fixed edition. Upper limits and both ends of interval reports remain events on a latent observation. Only the archive's single regional field is in scope.

Do not add or replicate rows. Repeated coordinates use one shared model prediction. The likelihood adds local covariance between co-located and nearby beds plus a nonzero independent noise term for each accepted row. Document exact coordinate repetitions and point/event overlaps in each input. Shared measurement, sampling or publication errors could violate the model. Equal coordinates alone neither establish duplicated evidence nor establish independence. The analysis bounds a fitted probability model and does not validate these geological assumptions. Flag any evidence of an unresolved duplicate before interpreting an affected result.

## Joint likelihood bound

For a discrete component $i$ let $B$ be the observation basis, $m$ the transport log thickness, $\sigma$ the scatter, $f$ its local fraction, $R$ the local correlation matrix and $s_j$ the recorded log error at row $j$. With the standard normal coefficient prior and the same observation regularization, the log beds have Gaussian covariance

$$
K=BB^\top + f\sigma^2 R +
  \operatorname{diag}\big((1-f)\sigma^2+s_j^2+10^{-9}\big).
$$

Order the exact point rows first. Preserve canonical order within each block. For a Cholesky factor with blocks $L$, $G$ and $H$, write

$$
K=\begin{bmatrix}L&0\\G&H\end{bmatrix}
\begin{bmatrix}L&0\\G&H\end{bmatrix}^{\!\top}.
$$

For the exact observations $y$ let $z=L^{-1}(y-m_E)$. Their marginal likelihood times the prior component weight is $a_i$, with a common factor omitted across components. The unobserved event logs $u$ have conditional mean $\mu=m_C+Gz$, covariance $S=HH^\top$ and precision $P=S^{-1}$. Their allowed rectangle is $A=\prod_j[l_j,h_j]$, possibly with $l_j=-\infty$. These equations refer to the underlying regularized Gaussian model. No expectation propagation, additional proposal jitter, component omission or stochastic correction enters.

Choose a finite interior box using the following deterministic rule. For each event let $\tau_j=1/\sqrt{P_{jj}}$ and let $d_j$ be the distance from $\mu_j$ to the allowed interval. Set

$$
w_j=\min\left(h_j-l_j,\frac{\sqrt{12}\,\tau_j}{1+d_j/\tau_j}\right).
$$

Project $\mu_j$ onto $[l_j+w_j/2,h_j-w_j/2]$ to get the box centre $c_j$. The width matches the conditional variance of an untruncated normal to a uniform interval when no boundary interferes. The distance factor shrinks it in a remote tail. This box is only a subset used to prove an inequality. Its centre never becomes an accepted observation.

The logarithm of the box volume plus the average Gaussian log density on it is

$$
J_i=\sum_j\log\frac{w_j}{\sqrt{2\pi}\,H_{jj}}
-\tfrac12\left(\lVert H^{-1}(c-\mu)\rVert^2+\sum_jP_{jj}w_j^2/12\right).
$$

Jensen's inequality gives $\Pr_i(A\mid y)\ge\exp J_i$. A matching upper bound $U_i$ is the least of one, the individual conditional marginal event probabilities and

$$
\prod_j \operatorname{erf}\!\left(\frac{h_j-l_j}{2\sqrt{2}\,H_{jj}}\right).
$$

For the product bound, condition successively on previous latent logs. Each conditional variance is $H_{jj}^2$. The maximum probability of a finite interval is attained when its midpoint equals the conditional mean. A one-sided interval contributes one. This argument permits arbitrary dependence allowed by $K$.

## From event probabilities to volume

Conditional on both blocks of bed logs the posterior coefficient mean is affine in $u$. The covariance is fixed. At any location, the joint density of $u$ times the conditional expected thickness is nonnegative. Its logarithm equals the Gaussian log density plus an affine function of $u$ and a nonnegative variance correction. Apply Jensen to this product on the finite box. The density contributes $J_i$ and the affine term averages to its value at $c$. Dropping the variance correction preserves a lower bound.

Let $W_i(c)$ be the [wedge volume floor](../enco-tail/methods.md#a-lower-bound-independent-of-the-earth-mesh) using the posterior coefficient mean at the box centre. The width is 1° about each component's own transport direction, at disk radii 800–900 km. Then

$$
E[V\mid y,A]\ \ge\
\frac{\sum_i a_i \exp(J_i) W_i(c)}{\sum_i a_i U_i}.
$$

Also report a second lower bound obtained by summing disjoint 50 km radial bands from 100 to 1,250 km over the same angular sector. Include only complete bands outside the inner continuation. This covers the shorter downwind peaks that the original single wedge could miss. Never add the single wedge to overlapping bands. Sum in log space and record any underflow in ordinary probability units. The bounds are mathematical inequalities before floating point rounding. Their scientific use is the size of the discrepancy, not the final digits.

With no bounded rows, $J_i=0$ and $U_i=1$. The single wedge calculation must reproduce the point-survey result. In small controlled examples verify that the event probability intervals bracket independent numerical integration, that dependent and coincident locations behave correctly, and that every finite box lies inside the event region. If an extreme lower bound appears, test the two candidate transport laws separately. A conservative upper bound for either corrected model uses its [whole-disk envelope](../enco-tail/methods.md#a-mesh-independent-comparison-of-likelihood-reweighting) conditioned only on exact data in the numerator and $\sum_i a_i\exp J_i$ in the denominator, using the same survey geometry and each model's own likelihoods.
