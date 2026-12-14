# A centre mismatch shared by all four synthetic fields

**All four analytic targets have a cusp in log thickness at the vent.** In every registered layout a single coherent regional field has strictly positive continuous log-error distance from the target, even with arbitrarily large coefficients. This is a feature of the synthetic experiment. It does not establish an observable error of any particular size on a physical deposit.

This is a post hoc analytical check prompted by the [continuous coefficient-ball calculation](COUPLED-RESULTS.md). It uses the [trial generators](../../../../benchmarks/wrapped_angular/calibration_design.py), the [model source](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular) and no results of survey fits. Take equal-area coordinates about the **same** centre, with radius $r$ in projected kilometres and bearing $\theta$. Work inside the smaller of the WGS84 disk radius and the model's rounded taper radius $2\times6371.007180918$ km. All analytic statements are in real arithmetic.

## The derivative at zero

Let $t=\log T$ denote true log cm. Write $\langle f\rangle$ for the mean of $f$ over bearing at fixed radius. In particular $\langle t\rangle$ averages the **log** values. For the synthetic pulses, in the notation of the [design](../DESIGN.md),

$$
T=\sum_j A_j(r/s_j)^{k_j-2}e^{-r/s_j}
\frac{\exp(\kappa_j(r)\cos(\theta-a_j(r)))}{I_0(\kappa_j(r))},\qquad
A_j=\frac{10^5 V_j}{2\pi s_j^2\Gamma(k_j)P_{k_j}(D/s_j)} .
$$

Here $D$ is the truth disk radius, $P_k$ is the regularized lower incomplete gamma function, $s_j$ a horizontal scale and $V_j>0$ a volume in km³. The directions and concentrations are real analytic along each ray near zero, with $\kappa_j(0)=0$. Each target has at least one pulse of shape $k_j=2$. Every other pulse has shape 11 and vanishes to ninth order at zero. Since $I_0(0)=1$ and $I'_0(0)=0$, the angular factor contributes only a first harmonic to the first derivative. Thus

$$
\left.\frac{d}{dr}\langle t\rangle\right|_{0+}
=-\frac{\sum_{k_j=2}A_j/s_j}{\sum_{k_j=2}A_j}<0 .
$$

Angular averaging and differentiation commute by smoothness of the ray expressions on a common compact neighbourhood of zero. In Cartesian coordinates the isotropic linear term in the radius prevents differentiability there. A Cartesian gradient alone would give a first harmonic, whose angular mean is zero.

In contrast, consider a single model branch, with mean $\mu$ and wrapped basis row $b$ in the three tested transport modes or the polar fallback. Its values at zero are independent of bearing and its first radial derivatives have angular orders at most one **with zero mean**.

* In the [transported mean](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L185-L231), $q=(s^2+r^2)^{1/2}$ and the rim factor are even near zero. Advection is a dipole, optionally tapered. Normalization is constant in space. All dilution terms have a factor $1-s/q=O(r^2)$ inside the log correction.
* In the [basis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L282-L327), the intercept, radial transitions and variance matching are even near zero. A harmonic of order $m>0$ is multiplied by $r^m$ times an even function, including the local terms. Only the first harmonic can give a nonzero first derivative at zero.

Each assertion holds separately for the inner continuation and for the **analytic extension of the exterior formula** all the way to zero. We need not claim that the fitted basis is analytic across the continuation knot. The radial factors, positive log arguments and nonzero variance denominators are real analytic along the extension inside the taper rim. Therefore $\langle\mu+b\beta\rangle'(0+)=0$ for every coefficient vector $\beta$ on either extended branch.

## Why an annulus is enough

Take any nonempty open annulus strictly inside this domain and a finite positive continuous loss density there, for example the [true volume weight](COUPLED.md#target-support-and-missing-areas). One may first restrict to a smaller closed annulus with nonempty interior. If a coherent log field agreed with the truth in this norm, continuity and strictly positive weights would give equality everywhere inside. Within a smaller open annulus avoiding its knot, real-analytic uniqueness on each ray would extend equality down to zero for that branch. The angular-average derivatives contradict equality.

For a fixed layout and transport, the possible fields for one component form a finite-dimensional affine subspace of the weighted $L^2$ space, hence a closed set. The union over the finite scales, amplitudes, powers, shapes and modes stays closed. Nonmembership gives **strictly positive distance** to this union. No compactness assumption on the coefficients enters this argument. It requires a continuous spatial loss, and yields no such conclusion for a finite list of probe locations.

A useful strengthening allows the sampling radius, directional support and upwind variances to vary. Split the smaller annulus into two concentric bands. If the knot lies at or below the split, use the exterior formula on the outer band. Otherwise use the interior formula on the inner band. The step at squared radius $x$, for squared knot $u$ and squared band length $a>0$, changes inside to

$$
\frac{x}{x+a}+\frac{a}{x+a}\left(\frac{u-x}{u+a}\right)^3.
$$

Writing $d=(u-x)/(u+a)$, the formula is exactly $1-a(1+d+d^2)/(u+a)$, a polynomial of degree at most two in $x$. Enlarge the interior radial span to all such polynomials times the fixed variance-matching factor. Allow all local columns even at zero support. The enlargement is still finite-dimensional and preserves the derivative property. The upwind variances in $[0,1]^{16}$ only translate this span by a **compact** family of means, since each translation depends continuously on them over the closed band. The sum of a closed subspace and a compact set is closed. Apply the distance argument on each band separately and take the smaller positive lower distance. The common centre, metric, finite scale and power lists and model formulas remain fixed.

## Fixed posterior quantiles

The quantile of a finite mixture generally lies outside any one of those affine spaces. A separate derivative argument applies to a fixed probability level $p\in(0,1)$ and the exact pointwise quantile $u_p$ of a **fixed** regional mixture. Its nonnegative, normalized weights $w_j$ do not depend on the prediction location. For Gaussian log means $m_j=\mu_j+b_j\beta_j$ and standard deviations $\sigma_j=\sqrt{b_j C_j b_j^\mathsf T}$, assume positive variances along the chosen extension. The mixture density is then positive. The implicit function theorem applied to $\sum w_j\Phi((u_p-m_j)/\sigma_j)=p$ gives real analyticity on each ray. At zero, writing $z_j=(u_p-m_j)/\sigma_j$ there,

$$
u_p'=\frac{\sum_j w_j \phi(z_j)(m_j'+z_j\sigma_j')/\sigma_j}
               {\sum_j w_j \phi(z_j)/\sigma_j}.
$$

All undifferentiated quantities at zero are independent of bearing. Also $\sigma'_j=b'_j C_j b_j^\mathsf T/\sigma_j$ has zero angular mean. Thus $\langle u_p\rangle'(0+)=0$, which again contradicts exact agreement on an annulus.

Why can the variance be kept positive on the continuation? In the [regional update](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/regional.py#L155-L172) with completed readings, condition additionally on all coefficients except the intercept. The intercept contribution has prior variance 16 and constant loading one when expressed in log cm. With the noise covariance $\Sigma$ in observation space, its conditional variance supplies the lower bound

$$
b_j C_j b_j^\mathsf T
\ \ge\ (1/16+\mathbf{1}^\mathsf T\Sigma^{-1}\mathbf{1})^{-1}
\ \ge\ (1/16+n/0.045)^{-1}.
$$

The least independent observation variance is $0.3^2(1-0.5)=0.045$ before sensor error and regularization. The added local covariance is positive semidefinite, being the Matérn $3/2$ kernel on embedded three-dimensional points. In particular $(1+c\|x\|)\exp(-c\|x\|)$ in three dimensions has nonnegative Fourier transform $32\pi c^3/(c^2+\|\omega\|^2)^3$ under the angular-frequency convention. For $n\le96$ the lower bound exceeds 0.0004, above the [numerical variance floor](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/field.py#L36-L49) of $10^{-12}$. Only the intercept's loading matters for this lower bound at a prediction location, so the argument also covers the analytically extended exterior branch.

The same conclusion holds for exact Gaussian conditioning on point readings and a positive-probability joint event in the remaining readings. For each label integrate its CDF over the remaining completed values $y$ under the conditional truncated Gaussian. Its conditional mean is affine in $y$, and its conditional variance is independent of $y$. To justify real analyticity after integration, extend the radius and the quantile argument to a small complex neighbourhood of any real pair on the branch. The imaginary part of the standardized CDF argument $z$ has magnitude at most $\eta(1+\|y\|)$ for arbitrarily small $\eta>0$ by shrinking that neighbourhood. Integration vertically from $\Re z$ gives

$$
|\Phi(z)|\le1+|\Im z|\exp((\Im z)^2/2)/\sqrt{2\pi}.
$$

For sufficiently small $\eta$ this is dominated by an integrable function under the fixed truncated Gaussian. Holomorphic integration and differentiation therefore preserve analyticity and the zero-mean derivative at the origin. Positive conditional densities preserve the implicit quantile argument.

These statements concern the exact latent regional laws. No claim is made for an added near-source deposit, bed residuals, numerical quantile interpolation, variance clipping that becomes active, or spatially changing weights. Nonidentity for each fixed posterior gives **no uniform quantitative bound** over all posteriors.

## How small can this discrepancy be?

Even a **fixed** initial slope mismatch can coexist with arbitrarily good agreement away from the vent. Choose an isotropic coherent log field $g$ without radial corrections, $d>0$, and $\epsilon>0$. Define a comparison truth

$$
t_\epsilon=g-d r\exp(-r/\epsilon).
$$

Its angular-average derivative at zero differs by $-d$ for every $\epsilon$. Yet its absolute log difference is everywhere at most $d\epsilon/e$. On any fixed annulus starting at $a>\epsilon$ it is at most $da\exp(-a/\epsilon)$. A constant adjustment restoring the exact volume of $g$ lies between zero and $d\epsilon/e$ and leaves the same global absolute bound and derivative. Hence the derivative argument gives no useful error scale by itself.

The [manufactured controls](../../../../tests/test_calibration_cusp.py) check the derivative signs, spectral branches, varying mixture locations and variances, and small-error example. The actual [coefficient-ball limits](coupled-combined.csv) require independent error calculations. The common synthetic cusp challenges every arm. It cannot isolate the effect of transport, demonstrate poor prediction on held-out observations or select a volume estimator.
