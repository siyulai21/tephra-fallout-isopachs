# What if the averaged sections are at different locations?

[Co-located design](../PLAN.md) · [Arithmetic-average bounds](../AVERAGES.md) · [Location inequalities](../../borshchevo/ENVELOPE.md) · [Evidence and limitations](../SOURCES.md)

## Why extend the calculation?

This is a secondary sensitivity study after the co-located analysis. Its proposal preceded examination of the new tail estimates. The specific comparisons and refined covariance bound below follow that examination. All three [earlier upper probability limits](../survival.csv) were below 2.5%. At 1.35 cm, hypothetical rounding down by half a tenth, the upper limit reached 2.4069%. The report is an excavation mean according to an earlier review. We do not know the sampling locations, count, definition of the mean or preservation of each section. Subsequently identified evidence raises a concern about reworking. No statistical precision about the formation of this deposit follows from the exercise.

Hold the historical training set, posterior component weights, common process and section error laws fixed. Allow **every section** in a finite arithmetic average to have its own location in the same closed geodesic disk around the K14 register point. Repeated positions are allowed. Use radii **10 m, 100 m and 1 km**. The first is comparable to a rounding unit in the fourth decimal place of the catalogue coordinates. The others test progressively wider localization assumptions. None is a known bound on the position of the excavation. No additional search over radii or section coordinates will enter these comparisons. Keep the 1.4 cm threshold primary, the 1.35 and 1.45 cm rounding checks secondary and zero radius as a control.

Use nonnegative, fixed averaging weights summing to one. Locations and weights may be arbitrary in advance. The test does not cover preferential selection by observed thickness, missingness tied to local preservation, additional sensor errors or mixtures of layers. Neither movement of the vent nor refitting after shifting a training location is covered.

## A common Gaussian process across locations

Work conditional on a single posterior component, including completed training readings, and reuse the symbols in [the earlier proof](../AVERAGES.md). Extend the regional Gaussian and local Matérn effect jointly to the nominal site 0 and any finite list of positions $p$. Write $C_p$ for their sum including the transported mean, **before** adding new independent section noise. The training covariance includes the original diagonal regularization. Conditional on the completed training data the shared-field prior update gives

$$
m_p=\mu_p+h_p^\mathsf{T}\alpha,\qquad
S_{pq}=b_p^\mathsf{T}b_q+f\sigma^2 k(p,q)-h_p^\mathsf{T}K^{-1}h_q,\qquad
\alpha=K^{-1}(y-\mu),
$$

where $h_p=Bb_p+f\sigma^2 r_p$ and $r_p$ is the vector of Matérn correlations with training sites. These finite-dimensional laws are consistent because the radial-angular Gaussian basis and Euclidean Matérn kernel on the lifted coordinates are positive semidefinite. The independent section noise has log variance $\nu^2=(1-f)\sigma^2$. It is independent of the common process individually. As a broader sensitivity class, allow arbitrary cross-section dependence preserving every conditional marginal. In fact the following inequalities use just the individual Gaussian laws conditional on the single nominal scalar.

Write $m=m_0$, $s^2=S_{00}>0$ and $Z=(C_0-m)/s$. The log of a section at $p$ conditional on $Z=z$ has mean $m_p+(s+g_p)z$ and variance $\nu^2+w_p$, where

$$
g_p=(S_{p0}-S_{00})/s,\qquad
w_p=\operatorname{Var}(C_p-C_0)-g_p^2\ge0.
$$

The co-located calculation sets $g_p=w_p=0$. Away from the centre a bound on the difference of marginal standard deviations alone does not control this conditional law.

## Uniform location limits

Put $a\in\{0,0.01,0.1,1\}$ for the disk radius in km. Use the scaled Lambert disk, $d=1.10$ km and the derivative bounds on the entire original 1 km neighborhood of the new nominal site as in [the position proof](../../borshchevo/ENVELOPE.md). Require the same wrapped crosswind-polar geometry with no local directional support, and $r_0$ within the specified domain. The chart displacement is at most $ad$. All changes obtained by derivative bounds integrated along a path in the 1 km neighborhood scale linearly with $a$. Write $D_b,D_\mu,G$ for the 1 km basis-norm, transported-mean and three-dimensional chord displacement bounds. They use the full disk of chart radius $d$ around the nominal site to bound the derivatives. Thus

$$
\|b_p-b_0\|\le aD_b,\qquad
|\mu_p-\mu_0|\le aD_\mu,\qquad
\operatorname{chord}(p,0)\le aG.
$$

For the Matérn function $k(t)$ at the component's correlation length and nominal chord distances $t_i$ to training sites define

$$
d_i=\max\{k(\max(0,t_i-aG))-k(t_i),\ k(t_i)-k(t_i+aG)\}.
$$

It follows that $|(r_p-r_0)_i|\le d_i$. Denote this vector by $d_{\rm loc}$ and put $F=f\sigma^2$. We have

$$
D=aD_\mu+aD_b\|B^\mathsf{T}\alpha\|+
 F\, d_{\rm loc}^\mathsf{T}|\alpha|,\qquad |m_p-m|\le D.
$$

Conditioning cannot increase the variance of any Gaussian linear contrast. Therefore

$$
0\le w_p\le w_p+g_p^2\le
\delta^2=(aD_b)^2+2F[1-k(aG)].
$$

A smaller upper limit on the slope change follows by retaining the **sign** of the covariance with the nominal site. For $\lambda=K^{-1}h_0$,

$$
s g_p=(b_p-b_0)^\mathsf{T}(b_0-B^\mathsf{T}\lambda)
       +F[k(p,0)-1-(r_p-r_0)^\mathsf{T}\lambda].
$$

Put $e=[aD_b\|b_0-B^\mathsf{T}\lambda\|+F d_{\rm loc}^\mathsf{T}|\lambda|]/s$. The bracketed correlation term $k(p,0)-1$ can only decrease $s g_p$. This gives the asymmetric bounds

$$
-L\le g_p\le H,\quad
L=\min\{\delta,e+F[1-k(aG)]/s\},\qquad H=\min\{\delta,e\}.
$$

Require $s>\delta$ to simplify inversion. If this fails, retain and report the blocked comparison.

## Jensen bounds that remain valid for heterogeneous sections

Put $v=\sqrt{\nu^2+\delta^2}$ and define

$$
\begin{aligned}
T_+(z)&=sz+H\max(z,0)+L\max(-z,0),\\
T_-(z)&=sz-L\max(z,0)-H\max(-z,0).
\end{aligned}
$$

At fixed $z$ every section's log mean lies between $m-D+T_-(z)$ and $m+D+T_+(z)$, with log variance between $\nu^2$ and $v^2$. Consider lognormal variables $X_\pm$ with log deviation $v$ and log means

$$
M_+(z)=m+D+T_+(z),\qquad
M_-(z)=m-D+T_-(z)-\delta^2/2.
$$

For each actual section thickness $X_p$, conditional on $z$, the ordinary mean lies between $E[X_-]$ and $E[X_+]$. The subtraction of $\delta^2/2$ is needed because increasing log variance increases the ordinary mean. To obtain the distribution of $X_+$, multiply $X_p$ by the ratio of ordinary means $E[X_+]/E[X_p]\ge1$, then by an independent mean-one lognormal with the remaining log variance $\delta^2-w_p$. This first increases every upper positive part and then increases its expectation by convexity. To obtain $X_-$, use the ratio $E[X_-]/E[X_p]\le1$ and the same remaining variance. The first step increases every lower positive part. The second again increases its expectation by convexity. Thus

$$
E[(X_p-k)_+]\le E[(X_+-k)_+],\qquad
E[(k-X_p)_+]\le E[(k-X_-)_+].
$$

Apply Jensen to the arithmetic average within each positive part, then substitute these uniform bounds. Use the previous [conditional tail-mean cuts](../AVERAGES.md) with $v$ in place of $\nu$. For an auxiliary standard normal $U$ independent of $Z$, put

$$
x_+(U)=m+D+h_+(U;v)-\log t,\qquad
x_-(U)=m-D-\delta^2/2+h_-(U;v)-\log t .
$$

Integrate $\Pr(T_\pm(Z)+x_\pm>0\mid U)$ using the positive slopes of $T_\pm$,

$$
\begin{array}{c|cc}
&x<0&x\ge0\\ \hline
A_+(x)&\Phi(x/(s+H))&\Phi(x/(s-L))\\
A_-(x)&\Phi(x/(s-L))&\Phi(x/(s+H)).
\end{array}
$$

The average of $A_-(x_-(U))$ over $U$ and the posterior weights bounds $\Pr(A>t)$ from below. The average of $A_+(x_+(U))$ bounds $\Pr(A\ge t)$ from above. Each integrand increases in the auxiliary probability coordinate, so the same endpoint sums apply with the new nonlinear transformations. The two widths are bounded by $1/N$ each. These bounds are conservative. Taking the worst conditional means at different signs of $Z$ need not correspond to one fixed list of sites or a single admissible law. An interval crossing a cutoff therefore does **not** establish that either conclusion can occur.

## Registered checks and decisions

* Require the co-located [receipt](../receipt.json) SHA-256 `f3fe7eec512e5ccbd9015fc2ab019800d833ec1adff355b587522af0f02ad95b`, including the fit, 8,192 components and all numerical tables. Use the same [source snapshots, two preflight records and historical production fit](../REPLAY.md). Fit once more to recover the unarchived covariance and local weight vectors. Require all earlier fold, report, digest and target checks. Compare the full nominal arrays by their earlier content hash. No new training data or posterior approximation is allowed.
* Before fitting, use manufactured cases to check the covariance identity, directional signs, piecewise normal integration, call and put dominance and the need for the lower log-mean subtraction. Test a zero displacement, a failure of $s>\delta$, zero and positive spatial fractions, duplicate sites and strict decisions near the cutoff.
* On the fitted model check the nominal chart coordinates with the direct authalic equations. Compare locations at each positive distance and at every multiple of 45° bearing from north by the production and independent transforms to $10^{-8}$ km, with geodesic inverse checks to $10^{-5}$ m. At all 24 probes rebuild the joint conditional means, variances and cross-covariances with the nominal site. Compare each bed mean and variance to the production marginal within $10^{-8}$. Require every sampled $D,L,H,\delta^2$ inequality, including nonnegativity of $w_p$, within $10^{-8}$ absolute. Check the 1 km mean and increment limits against the earlier geometric functions to $10^{-9}$. Use ordinary floating point and preserve maximum residuals and minimum slacks.
* For all four radii and all three thresholds use monotone left and right sums at $N=2048$ and $8192$. If either $8192$-cell probability bracket overlaps 0.025 or 0.975 after allowance, refine that radius and threshold once at $32768$ cells. Require nested, ordered sums, the endpoint widths implied by the integrands, and all zero-radius results at matching resolutions within $10^{-9}$ of the earlier bounds. Check nondecreasing uncertainty as the radius increases by testing for strict violations of nesting after accounting for the numerical brackets. Check every corresponding sampled one-bed probability against the envelope. Validate the integrals by independent scalar normal quadrature for the highest-weight component of each represented $(\sigma,f,\ell)$ group, with ties resolved by packet order. Require agreement inside the sums expanded by $10^{-9}$.
* Enlarge the outer endpoints by $10^{-9}$ absolute for comparisons. Retain a universal high miss only when the resulting upper endpoint is strictly below 0.025. Require the lower endpoint strictly above 0.975 for a universal low miss, or both endpoints strictly inside these cuts for guaranteed coverage. Otherwise withhold a direction. Report every tested radius and the largest tested disk at each threshold that retains a direction. Never infer that a larger disk changes the classification from a failure to prove it. The 1.35 cm case controls any high-miss claim across the entire rounding range.
* Retain the complete scalar checks, component summaries, probe and quadrature diagnostics, source and output hashes and failures. Withhold conclusions on a failed guard. The envelopes use real-arithmetic inequalities with numerical sensitivity checks, without directed floating-point certification. The result is specific to this fitted law and cannot address physical reworking or establish the actual section locations.
