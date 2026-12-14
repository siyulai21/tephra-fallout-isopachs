# A perturbation bound for all four geometric inputs

## Scope

The [opposing-variance check](continuation/) withheld a comparison in six of 29 surveys because the recomputed inner radius, directional support or equal-area axis scale differed from the stored value. Preserve those six blanks and all earlier bounds. This follow-up compares the two **complete mathematical laws** for every survey with a separate inequality. Register it before evaluating these new limits. The motivating discrepancies and the earlier limits are known. There are no new posterior fits or random draws.

Fix each survey's training coordinates $x_i$ in the original projected chart, readings, sensor errors, numeric endpoints and [observation semantics](FIELD.md). Use the two saved sets of geometry inputs as exact parameters. Write the axis scale as $a>0$, the unsampled radius as $R_0$, the directional support as $S$ and the sixteen opposing variances as $U$. A common nominal component has the same source scale, reach, eccentricity, direction, branch, power, amplitude, noise and local covariance settings in both laws. Require the same effective mode, either local-direction or crosswind-polar. If any label changes between zero and positive probability, withhold the limits.

We compare posterior probabilities on a **common state space**, the label, 126 standardized regional coefficients $\beta$ and completed numerical readings at the $b$ bounded rows. Pad any unused local columns with zeros in the design and retain their independent standard normal coefficients. Integrate out the shared local bed before this comparison. Do not add the realized sensor errors to the state. Keep all 225,792 labels before numerical selection. The label probabilities are normalized over the positive support.

The functions taking a state to a field, location or integral can change. A separate margin argument below addresses certain CDFs. The state limit alone says nothing about arbitrary events of a changed function of the state.

## A high-probability set under each law

Conditional on the label and coefficients, all $n$ readings have joint Gaussian mean $\mu+B\beta$ and covariance

$$
\Sigma=\operatorname{diag}((1-f)\sigma^2+e_i^2+10^{-9})+f\sigma^2 K_\ell.
$$

Here $e_i$ are the sensor standard deviations in log units, $f\in\{0,1/2\}$ and $K_\ell$ is the [spherical local kernel](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L246-L254) with $\ell\ge3$ km when $f>0$. Each covariance has eigenvalues at least $(1-f)\sigma^2\ge\nu^2=0.045$, even at repeated locations.

Put the $m=n-b$ exact rows first. Let $C$ be the lower Cholesky factor of $\Sigma$, and $Z=C^{-1}(Y-\mu-B\beta)$ with the exact values fixed. Following the [earlier normalization](CONTINUATION.md), let $P$ be the joint measure after applying the density of the exact readings divided by $M=(2\pi\nu^2)^{-m/2}$, before restricting the other readings to their reported sets $A$. Define $p=P(A)$ and denote the normalized restriction by $P_A$. Use $Q,q,Q_A$ for the other geometry, with $Z'$ using its own means and covariance. Both geometries admit the same observation event on these completed-reading coordinates. Use the earlier isotropic-component box calculation separately in each law to obtain a common lower log evidence $-D\le\min(\log p,\log q)$.

For the first law,

$$
\int \exp((\|\beta\|^2+\|Z\|^2)/4)\,dP\le2^{(126+b)/2}.
$$

The first $m$ standardized coordinates are fixed at given label and $\beta$. Their normalized Gaussian density times $\exp(\|Z_{1:m}\|^2/4)$ is at most one by the eigenvalue bound. Conditional on those readings the remaining $b$ coordinates are standard normal before imposing $A$, contributing $2^{b/2}$. Integrating the remaining coefficient term under its original prior contributes $2^{126/2}$. The same proof holds for $Q$ with $Z'$.

Fix $\epsilon=10^{-14}$ and set

$$
R^2=4\left[D+\frac{126+b}{2}\log 2+\log(1/\epsilon)\right].
$$

Under $P_A$ the set $\|\beta\|^2+\|Z\|^2\le R^2$ has probability at least $1-\epsilon$ by Markov's inequality. Under $Q_A$ the corresponding statement uses $Z'$. We need no assumption about either probability of the **intersection** of the two good sets.

## A bound on all common events

Let $d_\mu$ bound every absolute change in the training means and $d_B$ bound the Euclidean norm of the change in every training basis row. Let $\eta$ bound $\|\Sigma'-\Sigma\|_2/[(1-f)\sigma^2]$. Geometric bounds are derived below. Let $w_-, w_+$ be the extremal signed log ratios of second to first label priors over common positive support. Compute them from the branch fractions in the [opposing-variance study](CONTINUATION.md#two-complete-laws), using logarithms of one plus small increments. Define

$$
t=\sqrt n(d_\mu+R d_B)/\nu,
\qquad
L=\frac12\left[w_+-w_-+n\log(1+\eta)+\eta R^2+
2\sqrt{1+\eta}\,R t+t^2\right].
$$

For every label the eigenvalues of $\Sigma'^{-1/2}\Sigma\Sigma'^{-1/2}$ lie between $1/(1+\eta)$ and $1+\eta$. Indeed $\Sigma\preceq (1+\eta)\Sigma'$ and conversely. The absolute log determinant change is at most $n\log(1+\eta)$. Holding the old residual vector fixed, the change in its squared Mahalanobis norm is bounded by $\eta\|Z\|^2$, and its new norm is at most $\sqrt{1+\eta}\,\|Z\|$. On the first good set the displacement of the conditional means has new Mahalanobis norm at most $t$. The triangle and Cauchy–Schwarz inequalities bound the additional change in the squared norm by $2\sqrt{1+\eta}\,R t+t^2$. The same bounds hold in reverse on the second good set.

Writing $h=(w_-+w_+)/2$, the first good set therefore gives $dQ/dP\ge e^{h-L}$ there. The second gives $dP/dQ\ge e^{-h-L}$ there. The common Gaussian densities are positive. For any event $B$ with $z=P_A(B)\ge w=Q_A(B)$, integrate the first inequality on $A\cap B$ and the second on $A\setminus B$ to get

$$
qw\ge e^{h-L}p(z-\epsilon),\qquad
p(1-z)\ge e^{-h-L}q(1-w-\epsilon).
$$

When $d=z-w>\epsilon$, both right sides are positive. Multiplying cancels the unknown normalization and common shift. Subtracting the same quantity on both sides gives

$$
(1-\epsilon)(d-\epsilon)
\le(e^{2L}-1)w(1-z)
\le \frac{e^{2L}-1}{4}(1-d)^2.
$$

The second inequality uses $w+(1-z)=1-d$. Set $x=(d-\epsilon)/(1-\epsilon)$, so $4x/(1-x)^2\le e^{2L}-1$. Equivalently $(1+x)/(1-x)\le e^L$. Interchange the laws for the other sign. Thus in the convention $\operatorname{TV}=\sup_B|P_A(B)-Q_A(B)|$,

$$
\operatorname{TV}(P_A,Q_A)\le\epsilon+(1-\epsilon)\tanh(L/2).
$$

This bound also holds for any **common** measurable transformation of the state. For identical geometric inputs use the exact zero limit. The argument allows different good sets and arbitrary dependence among the bounded readings.

## Geometric bounds on the training rows

The following constants deliberately favor simple envelopes. All distances are numerical values in km. A prime denotes the second geometry. Write $\Delta_R=|R_0'-R_0|$, $\Delta_S=|S'-S|$, $\Delta_U=\max_i |U_i'-U_i|$. For each training row let $p_i=(x_{i1}/a,a x_{i2})$ and similarly $p_i'$. Use

$$
r_*=\max_i\max(\|p_i\|,\|p_i'\|),\qquad
\Delta=|a'-a|\max_i\sqrt{(x_{i1}/(aa'))^2+x_{i2}^2}.
$$

Thus $\|p_i'-p_i\|\le\Delta$. Require $r_*<D_m=2(6371.007180918)$, the diameter in the model's taper. Set

$$
J=\frac{r_*}{D_m^2\sqrt{1-(r_*/D_m)^2}},\qquad
F=(1+r_*J)\Delta,\qquad
H=(F+\Delta)/3.
$$

Writing $r=\|p\|$, $\rho=\sqrt{1-(r/D_m)^2}$, $q_s=\sqrt{s^2+r^2}$ and $z_s=(p_2+\mathrm i p_1)\rho/q_s$ at scale $s\ge3$, the change of $\rho$ is bounded by $J\Delta$, that of $p\rho$ by $F$, and that of $z_s$ by $H$. The last uses $|q_s'-q_s|\le\Delta$, $|z_s|\le1$ and $q_s'\ge3$. These bounds also apply at the vent without dividing by $r$.

### Transport and covariance

The non-dilution part of the [log mean](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L183-L231) has radial derivative with respect to $q_s$ bounded by $3/s+\alpha$, holding the signed advective coordinate fixed. That coordinate changes by at most $F$ and $\alpha\le1/(30\cdot0.02)=5/3$. In the dilution terms the core $c=s/q_s$ and deflection $v=1-\Re(e^{-\mathrm i\theta}z_s)$ change by at most $\Delta/3$ and $H$. The functions $c(1-c)$ and $1-c$ are 1-Lipschitz, $0\le v\le2$, and the derivative of $(v/2)^3$ is at most $3/2$.

Bound every cubic $49\, U c(1-c)(v/2)^3$ perturbation by using the maximum eccentricity ratio 49. The extra linear term when present is bounded using $49\,v$ times either $1-c$ or $c(1-c)$. Each logarithm has derivative at most one in magnitude before the factor three. It follows that

$$
d_\mu=(1+5/3)\Delta+(5/3)F+
147\left[(\Delta_U/4+\Delta/3+3H/8)+(2\Delta/3+H)\right]
$$

suffices for all three branches, including the ordinary cubic shared by all.

For the covariance each point in the three-dimensional spherical embedding changes by at most $G=\sqrt{F^2+(2r_*\Delta/D_m)^2}$. A pairwise distance changes by at most $2G$. The local kernel at argument $d$ has the form $(1+d)e^{-d}$ with derivative bounded by $1/\mathrm e$ in magnitude and argument $\sqrt3$ times distance divided by $\ell\ge3$. Bounding a matrix norm by $n$ times the maximum entry and using $f/(1-f)\le1$ gives

$$
\eta=n\,\frac{2\sqrt3}{3\mathrm e}G .
$$

### Regional basis

For [one radial band](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L277-L327) of length $l\in\{3,12,48,192,768,3072,12288\}$, divide out amplitude over $\sqrt3$. The ordinary multiplier $r^2/(r^2+l^2)$ is bounded by one, with derivative at most $1/l$. For the constant harmonic add

$$
\frac{l^2}{r^2+l^2}\left(\frac{(R_0^2-r^2)_+}{R_0^2+l^2}\right)^3.
$$

The result stays between zero and one. The ratio in parentheses has each partial derivative bounded by $1/l$ off the boundary, using $r\le R_0$ in its positive region. It is continuous across that boundary, so the product rule and a Lipschitz bound give a change at most $(5\Delta+3\Delta_R)/l$ for either multiplier.

Before multiplying by a radial band, write the wrapped angular feature vector as $N(z)v(z)/\|v(z)\|$, with $z=z_s$. The vector $v$ has constant term one and sine/cosine pairs from the complex powers $z^j$ with coefficients bounded by $\sqrt2$, $1\le j\le8$. This divides out the common first heat weight. Its norm is at least one. Since $|z^j-w^j|\le j|z-w|$ on the unit disk, its change is at most $\sqrt{2\sum_{j=1}^8j^2}H=\sqrt{408}H$. Normalizing each vector cannot increase this difference when both norms are at least one, by expanding the squared distance in terms of the two lengths and the angle between vectors.

Here $N^2=1+\sum_{j=1}^3 |z|^{2j}/j^{2p}$ with angular power $p\ge1$. Its square root $N$ is at most $\sqrt3$. Viewing it as the norm of $(1,z,z^2/2^p,z^3/3^p)$ shows that its change is at most $\sqrt3 H$. Therefore the angular feature vector changes by at most $\sqrt3(1+\sqrt{408})H$. The maximum amplitude is two, so a full band changes in Euclidean norm by at most

$$
D_l=2[(5\Delta+3\Delta_R)/l+(1+\sqrt{408})H].
$$

The intercept does not change. For local harmonics $j=1,2,3$, let $L_j=48,12,12$ respectively. The local correction is the real and imaginary pair of $S(z_3^j-z_s^j)(L_j/\sqrt{L_j^2+r^2})^j/j$. Its difference of powers has magnitude at most one because the two complex numbers have identical direction and $|z_3|\ge|z_s|$. Its change has magnitude at most $2jH$. The length envelope changes by at most $j\Delta/L_j$. Combining the blocks gives

$$
d_B=\sqrt{\sum_l D_l^2+\sum_{j=1}^3(\Delta_S/j+2H+\Delta/L_j)^2}.
$$

## Common physical cells and threshold margins

For field evaluation use **common axis-scaled coordinates** $u$ on the authalic equal-area disk. In one model the evaluation point in the original chart is $(a u_1,u_2/a)$, in the other it is $(a' u_1,u_2/a')$. Both maps have unit determinant. The comparison integrates over the matching [whole Earth ellipse](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/core/earth.py#L39-L55) for each axis scale. It does not hold an older numerical integration grid fixed while changing only the axis in the field evaluator. This comparison also applies to an identical fixed positive-area subset of this disk. No claim is made for two different masks or for an unscaled chart position held constant when the axis changes.

At a common $u$ the radius, taper, advective coordinate, angular features and local kernels agree. Only the cubic dilution, inner extension and strength of the local directional correction may change. In particular no derivative of the rim near the antipode is required. The model clips the taper at zero. On either law's own good set a uniform bound on the change in log thickness is

$$
c=\tfrac{147}{4}\Delta_U+
R\sqrt{\sum_l(6\Delta_R/l)^2+\sum_{j=1}^3(\Delta_S/j)^2}.
$$

The same bound holds for the log volume of any of the common regions by exponentiating before integration. A state with this small change may nevertheless cross a threshold. Condition under the first law on the common state except the additive intercept. Including the exact readings and completed bounded readings gives an intercept variance $(1/16+\mathbf 1^\mathsf T\Sigma^{-1}\mathbf 1)^{-1}\ge(1/16+n/\nu^2)^{-1}$. A fixed-location log thickness and a coherent log volume are each this intercept plus a known constant. Their marginal densities are bounded by $\sqrt{(1/16+n/\nu^2)/(2\pi)}$.

Compare the two functions under the **unrestricted first conditional law** $P_A$. A one-sided CDF change is bounded by the bad-set probability $\epsilon$ plus the original probability in an interval of length $c$. Do not condition the Gaussian intercept on the good set. Changing from the first state law to the second costs at most the common state TV bound $T$. Thus every absolute difference at a fixed threshold is bounded by

$$
\min\left(1,\ T+\epsilon+c\sqrt{(1/16+n/\nu^2)/(2\pi)}\right).
$$

Use zero for identical inputs. This is neither a bound on arbitrary events of exact functions nor a bound on quantile changes, expected volume or the integral of a pointwise median.

## Checks and retained evidence

* Use all 29 surveys, in order, from the [archived continuation comparison](continuation/continuations.json). Verify its source, geometry, packet and input identities. Reuse its recomputed witness and evaluate the same isotropic evidence box using the stored parameters. Inspect no trial forecasts. Record both witness inputs, the training extent and coordinate perturbation factor, prior extrema, $R$, all geometric constants, TV and CDF limits, and whether the earlier comparison withheld its result. Keep earlier entries unchanged. Report vacuous limits and failures, including mismatched support. Never silently remove a case.
* Test zero perturbation, unequal support strength, zero label weights, changed positive support, both powers, all scales, both amplitudes and every dilution branch. On manufactured training rows check direct mean and basis changes at the vent, near the inner transition and far from the source, including a change in axis scale. Check kernel and conditional covariance perturbations at repeated locations and the common-coordinate bounds at the rim. Compare calculated envelopes to numerical values with absolute allowance $10^{-9}$ for the tests. Check that the input dimensions, noise bounds, spectrum and geometric constants match the frozen model.
* On small distributions with equal total mass, test the two-event odds inequality and its inversion, including distinct good sets and the zero-error limit. Under a manufactured Gaussian reading model with an exact and an interval row, correlated conditional errors and one random intercept, compare analytical or quadrature posterior probabilities, evidence and density to the bounds. Include a case where the two readout functions differ at the same state, demonstrating the need for the threshold allowance. Require agreement with analytic controls within $10^{-9}$ and with inequality directions up to that tolerance. A failed control blocks use of positive claims.
* The deterministic inequalities concern the specified continuous Gaussian models. Implementation and verification use binary64 with accurate small-difference formulas for prior ratios and axis changes. They provide no directed-rounding guarantee. Archive replay checks all limits, inputs, software digests and statuses. Rebuilding from the [frozen survey edition](OCCUPANCY.md) additionally checks geometric and observation inputs. No mask comparisons, model ranking, confidence coefficients or field predictions are introduced.
