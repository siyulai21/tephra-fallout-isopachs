# Three log-Gaussian components observed at different resolutions

[Study and field results](README.md) · [Fixed process and holdouts](PLAN.md) · [Numerical implementation](../../../src/empirical_isopach/models/phase_allocation.py)

## Fast comparison

Let $x_i=(\log W_i,\log E_i,\log H_i)$ have mean $\mu_i$ and cross covariance $K_{ij}C$. The same within-site covariance $C$ applies everywhere. $K$ is a correlation matrix on sites. This separability and the fixed positive site variance are working assumptions. They do not represent known measurement errors. The radial thinning of W and flat medians for E and H may miss important variation. In particular, the geographic check cannot separate a change in mean trend from residual spatial correlation.

An isolated layer observes one coordinate. A cumulative reading observes $y_i=\log(\exp x_{i1}+\exp x_{i2}+\exp x_{i3})$. Even at zero coupling, $y_i$ depends on both thin layers. When both kinds are present, include their cross covariance. Project a held reading $Y$ onto the vector $U$ of supplied log readings by

$$
\widehat Y = \mathbb E Y + \operatorname{Cov}(Y,U)\operatorname{Var}(U)^{-1}(U-\mathbb E U).
$$

The Schur complement gives the prior mean squared error of this projection. Its square root is `log_rms`. This is an unconditional risk under a specified process. Treating it as the posterior standard deviation would require additional justification.

[Implementation](../../../benchmarks/phase_triplet.py). Write $D x=(x_2-x_1,x_3-x_1)$ and $LL^\top=DCD^\top$. Then $z_i=L^{-1}D(x_i-\mu_i)$ has standard normal coordinates with cross covariance $K_{ij}I_2$. The nonlinear part $y_i-x_{i1}$ is a function of $z_i$ only. Expand it in products of orthonormal Hermite polynomials, using tensor Gauss–Hermite integration. The constant gives the mean correction. Transform the two linear coefficients back through $L^{-1}D$, then add the loading on $x_{i1}$. The remaining terms are orthogonal to all Gaussian components. For multi-index $(a,b)$ with $a+b\ge2$ add $c_{i,ab} c_{j,ab} K_{ij}^{a+b}$ to the sum covariance. This also works for negative correlations.

## One deposit

If $m_\ell$ is the conditional mean of log depth for component $\ell$ given **the same data** as $m_T$, convexity of log-sum-exp requires

$$
\sum_\ell \exp m_\ell \le \exp m_T.
$$

Equality is unnecessary. A common set of positive weighted draws respects this inequality. Each draw also sums exactly in centimetres. For an additive mean in cm, average the draw depths directly.

The [affine predictions](coherence.csv) reverse the inequality by over 0.001 log at 190 of 1,152 single-site tests and 26 of 468 full-training checks at isolated sites. None of the 144 gap predictions reversed it. None of the full-training predictions fell below the observed partial sum. Counts include repeated conditions at the same sites. In the main Layers case at ρ = 0.5, S7 gives 290.8 cm from the three exponentiated component predictions against 263.6 cm for the total. Direct conditioning with the Student proposal gives 276.7 against 280.8 cm. Both totals still fall short of the 469 cm measurement.

A stronger failure is possible in general. With three independent standard normal component logs, symmetry and Gaussian integration by parts give slope $1/3$ for the linear regression of log total on log H. At $\log H=3$, the projection is at most $\log 3+1/2+1$, below 3. The predicted total is smaller than a measured component. This example is synthetic.

## Conditioning on measured sums

At a cumulative site, subtract known components from the measured depth. Let $R>0$ remain. Pick an unmeasured reference component with log thickness $x_0$ and define $z_j=x_j-x_0$ for every other unknown. Then

$$
x_0=\log R-\log(1+\textstyle\sum_j \exp z_j),\qquad x_j=x_0+z_j.
$$

The transformation from $(\log R,z)$ to the unknown logs has absolute determinant one. Subtracting the first Jacobian row from every other row leaves the identity on the ratio coordinates. Using log measured total instead of $\log R$ multiplies the determinant by $T/R$, constant for that site's given observations. When only one component is unknown its log is fixed. If the residual is nonpositive, reject the incompatible record.

Stack all three logs at cumulative training sites and only measured logs at the remaining training sites in $x$. Marginalize unobserved variables at isolated sites. With corresponding mean $\mu$ and precision $P$ of this **marginal** Gaussian law, the allocation density for all ratios is proportional to

$$
\pi(z)=\exp\{-\tfrac12(x(z)-\mu)^\top P(x(z)-\mu)\}.
$$

For each proposed allocation, sample the held logs using the ordinary conditional Gaussian with that completed vector. Compute each total from those same logs. Weight all held quantities together by $\pi/q$ where $q$ is the proposal density on $z$. Normalize within each scramble and average the four estimates. These are numerical conditional forecasts for the assumed law, with no allowance for preservation error, limits above the fitted endpoint, ascertainment, uncertain parameters or unknown layer presence. The calculations do not supply a validated spatial volume posterior.

## Why the proposal matters

Let $J$ be the derivative of $x$ at the selected mode. We started with a Gaussian of precision $G=J^\top PJ$. If a direction $v$ has $x(z+tv)=t h+O(1)$ as $t\to\infty$, the log second-moment integrand $\log(\pi^2/q)$ has quadratic coefficient

$$
\tfrac12 v^\top G v-h^\top P h.
$$

For one total-only site increase both ratios together. Only the log of the reference component eventually decreases linearly. Thus $h$ is minus its coordinate vector. Bounded transverse perturbations preserve the leading term, so a positive coefficient implies divergence in a tube of positive cross section. At Hidden Harbor S82 in the gap, $v^\top G v/(h^\top P h)$ is 3.500 paired and 3.451 with layers. Both exceed 2. Across all 66 fits the [test](../../../tests/test_novarupta_allocation.py) finds at least nine such directions per fit. This concerns raw importance weights under continuous Gaussian sampling. It does not imply that every finite scrambled Sobol estimate is poor.

**Use a Student proposal on the ratios.** Take a multivariate t with 8 degrees of freedom centered at the same mode and scale matrix $G^{-1}$. Divide each Gaussian ratio perturbation by a common $\sqrt{\chi^2_8/8}$, leaving the conditional Gaussian innovations alone. Since the contrasts satisfy $\|z\|\le\sqrt3\|x\|$, positive definite $P$ forces Gaussian or faster decay in the bound on the kernel outside a compact set. The reciprocal Student density grows polynomially. The continuous weights have finite second moment. This removes a tail failure. It cannot certify the quality of any finite run or exclude separated modes.

The two optimizer starts can agree on a stationary point with negative curvature. For independent standard logs, $T=1+2\exp(2)$ and known $H=1$ put both starts at zero log ratio and negative log kernel 4. At $z=2$ the objective is about 3.45. The implementation checks gradient and positive curvature of the exact negative log density at the proposed mode. The mathematical reviewer verified those checks for every fit. The scale uses the positive Gauss–Newton form.

## Verification

* Starting revision `c64d02e5`. The [study plan](PLAN.md) fixes the input hashes. The [comparison program](../../../benchmarks/novarupta_triplet.py) checks the corrected locality digest. [Case tests](../../../tests/test_novarupta_triplet.py) check symmetry, units, covariance, withheld-value perturbation, geographic exclusions and table replay. From 40 nodes per dimension and degree 20 to 80 and 40, maximum absolute log forecast changes were $1.45\times10^{-7}$ for the main design and $1.04\times10^{-7}$ for the sectors. The maximum change in the Jensen discrepancy was $5.98\times10^{-8}$.
* One specialist computed a direct four-dimensional integral before comparison. A second reimplemented the allocation-free projection using the average and difference of the two cap logs. The latter checked 5,328 forecasts, 3,168 sector predictions and controls, 720 score rows and the spatial masks. Differences in log forecasts from the archived rounded values were below $3\times10^{-9}$. A third checked conditional transformations, modes and weight tails. Physical-coordinate quadrature in a one-ratio problem and a separate Student density calculation are covered by the [allocation tests](../../../tests/test_novarupta_allocation.py). These tests address numerical and interpretive questions on shared evidence.
* The original [forecasts](allocation.csv) and [diagnostics](integration.csv) preserve two failed gap calculations. Use [refined forecasts](allocation-gap.csv) and [diagnostics](integration-gap.csv) for those two. Both passed at 524,288 draws per scramble. See [refinement](REFINEMENT.md) for the rule. Retain the Gaussian calculation for comparison only.
* The [Student calculation](allocation-student.csv) passed all 66 [screens](integration-student.csv). Seventeen stopped at 32,768, 46 at 131,072 and three at 524,288 points per scramble. Minimum effective fraction 0.0685, largest normalized weight 0.00974 or less, maximum log range 0.01974 and change 0.00901 or less. These are diagnostics of sampled weights and replicate variation. The [protocol](TAILS.md) supplies the seeds. The largest change from the completed Gaussian calculation was 0.00542 or less in a scored log forecast and 0.00316 or less in any mean loss. The [decision](README.md) held. No observations were replaced or withheld selectively.
