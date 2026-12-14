# Separate model volume from the shape of dispersal

## Why make this comparison?

The [original prior](../enco-radial-prior/README.md) can produce more material than Earth's entire volume. Changing where the regional kernel is centred in log thickness can alter this result without changing a single spatial derivative. Does an explicit volume coordinate remove that sensitivity? Can a broad, proper reference distribution prevent catastrophic extrapolation without losing the fit at measured beds?

Register this development study before any new numerical result. The failure mechanism, historical packets, ordinary point likelihoods, [candidate means](../transport-normalization/design.md), and adverse missing-sector forecasts are known. No result below can establish out-of-sample transfer or authorize a change of default. Restrict the first test to the historical Gaussian point likelihood. Interval censoring, primary-volume validation and generalization require separate checks.

## What changes

Fix the survey, origin, all effective covariance and dilution settings, and all 225,792 labels in the [released implementation](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6760597b19909550764943401e9cfb32dd9c3ef4). Write $u(x)=m(x)+B(x)z$ for log thickness in cm after removing **only the independent constant column** of the released basis. Preserve the radially continued terms, including their values at the vent. The released amplitude adds $a\sim N(0,16)$ to this field. For an authalic disk of radius $D=2R$ km, define

$$K(z)=\log\left(10^{-5}\int_{\rm disk}\exp(u(x))\,dA\right).$$

Draw log bulk volume $t$ in km³ independently of the full label and $z$. Set $a=t-K(z)$. Then the coherent field integrates to $\exp(t)$ for each realization. The Jacobian of the translation between $a$ and $t$ is one. Adding a spatially constant value to $m$, even one depending on the label, changes neither the field nor its likelihood at fixed $(z,t)$. The original and planar-normalized shapes are therefore identical under this change. Count them once. Tapered advection changes spatial gradients and must be tested separately.

An excessively large prescribed volume would still yield an excessively large deposit. This construction allows testing and disclosing that probability directly. It does not by itself fix site preservation, missing lobes, eccentricity selection, local peaks or a poorly chosen prior. The integral of the pointwise median also generally differs from the median of $\exp(t)$.

### Reference prior without a fitted eruption-size distribution

Use a comparison anchored to the existing scales. Draw an **independent** core scale $s$ from 3, 12, 48 or 192 km, attenuation length $L$ from 30, 100, 300, 1,000, 3,000 or 10,000 km, all pairs equally weighted. Use the log integral of each still-air kernel with the original intercept variance 16 and no other random correction as a 24-component normal mixture. Changing variables to $q=\sqrt{r^2+s^2}$, the integrand in $q$ is proportional to the negative derivative of $\exp(-(q-s)/L)/q$. The 24 centres are therefore

$$
\mu_{sL}=\log\left[\frac{2\pi\,10^{-3}s^2}{1+s/L}
\left(1-\frac{s}{q_D}e^{-(q_D-s)/L}\right)\right],\qquad q_D=\sqrt{D^2+s^2}.
$$

These labels are used for volume only. Do not link them to a particular field shape. This is a mathematically reproducible prior sensitivity, with no claim about the size or frequency distribution of real eruptions. Repeat the same comparison after moving all centres by $-\log 100$ and $+\log 100$. Do not select a shift based on predictive results. Report prior quantiles, mean and exceedance at 100, 10,000, 1,000,000 km³ and Earth volume for all three. Use stable log survival probabilities even if a linear result vanishes.

## Likelihood and proposal with no dependence on a volume estimate

Let $y$ be the $n\ge1$ exact log readings. With the original treatment of reported minima, site noise, local bed covariance, measurement errors and diagonal reading variance addition, write

$$ y=m+Bz+\mathbf1a+\epsilon,\qquad z\sim N(0,I),\quad\epsilon\sim N(0,E). $$

Remove the amplitude from the label proposal by integrating against Lebesgue measure $da$ once. Use this only as a common importance proposal. If $C=E+BB^T$, $c=C^{-1}\mathbf1$, $h=\mathbf1^Tc$ and $P=C^{-1}-cc^T/h$, the integrated density is

$$
L_0=(2\pi)^{-(n-1)/2}|C|^{-1/2} h^{-1/2}
\exp\{-\tfrac12(y-m)^TP(y-m)\}.
$$

Equivalently this is the density of the $n-1$ differences from **any** reference site. For $n=1$ it is one. It is invariant to adding a common log offset. Use the prior probability of each complete label times $L_0$, including all positive masses. Retain the equal factors on scale, geometry and noise labels in reported marginal likelihoods. The conditional distribution of $z$ under this proposal is Gaussian with mean $B^TP(y-m)$ and covariance $I-B^TPB$. Use linear solves and sampling with a conditional Gaussian simulation or checked factorization. A whitened projection avoids subtracting two large quadratic forms.

For each such draw let $d^2=1/(\mathbf1^TE^{-1}\mathbf1)$ and $a_*=d^2\mathbf1^TE^{-1}(y-m-Bz)$. Conditional on $z$, the flat proposal for $a$ has mean $a_*$ and variance $d^2$. For one volume component with variance $\tau^2=16$ and mean $\mu_j$, let $t_*=a_*+K(z)$. Its relative weight and posterior law are

$$
w_j=\phi(t_*;\mu_j,\tau^2+d^2),\qquad
t\mid j,z,y\sim N\left(
\frac{\tau^2 t_*+d^2\mu_j}{\tau^2+d^2},
\frac{\tau^2d^2}{\tau^2+d^2}\right).
$$

Here $\phi(x;\mu,v)$ is a density with variance $v$. Average the 24 weights and retain each contribution to the conditional CDF. The weight is bounded by $1/\sqrt{2\pi\tau^2}$, which may still be inefficient when every component has low marginal density. With the original independent amplitude, use $\mu=K(z)$, or $K(z)$ minus the exact planar shift for that mean. This supplies matched original, planar-normalized and tapered controls. In these cases the **analytic** evidence ratio conditional on the label is $\phi(c^T(y-m)/h; a_0,16+1/h)$ for the corresponding amplitude centre $a_0$. Compare to the production Gaussian point likelihood with the intercept restored before evaluating the new law.

## Fixed checks and data

1. Compute the analytic prior and a proof-of-implementation suite before interpreting a field result. Check all 24 isotropic integrals by independent one-dimensional integration over radius. Also test a uniform field, a normalized radial tilt with known integral, and a general shape under spatially constant shifts of ±250 log units. Check the contrast density against direct multivariate differences for each choice of reference site, the conditional mean and covariance against Gaussian conditioning on those differences and the weights and posterior CDFs against direct integration for a manufactured low-dimensional problem. Include correlated bed errors, one point, duplicated coordinates with independent noise and a near-constant spatial column. Test permutation and uniform log-thickness translation. A translation of both readings and volume-prior centres should preserve evidence and translate log volumes by that amount.
2. Measure the effect of the prior on three **development** cases. The cases respectively stress a catastrophic original expectation, a second prior-tail failure, and an extreme forecast failure when a quadrant is withheld. Keep the full 42, 123 and 76 point likelihoods including any repeated positions or minimum-as-point conventions. No artificial rows, station noise or inferred zeros. Freeze the following SHA-256 digests relative to [the input folder](../../../data/inputs/).

| Case | Fitting CSV | SHA-256 |
|---|---|---|
| Enco | mocho-enco-field-sections-fitting.csv | 57d3bf731a7a881109fd04a0f81baf782ba8d7a2ff51bbe83cbccb267c7fddac |
| Pollena | vesuvius-pollena-472-di-vito-2024-fitting.csv | 8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535 |
| Cordón Caulle | cordon-caulle-2011-unit-i-fitting.csv | 1943ae6ed6172a4a11ac851996a31c06b7c58402a6833cd008aa91f0af414b3e |

3. Recalculate the original, normalized and tapered **unfiltered** log evidences against the production screen in every label. The two translated shapes must agree under the contrast likelihood and the new prior. Compare their label distributions before and after restoring the original intercept laws, probability on the specific $(192,30,0.98)$ group, relative weight concentration, and log marginal likelihood. Report relative changes separately for each case. Marginal likelihood depends on the arbitrary prior width. It cannot establish predictive calibration.
4. Use four independent streams of 2,048 proposal draws per case per distinct shape law. Generate labels from the exact contrast probabilities by inversion with independent uniforms. Generate independent Gaussian coefficients conditional on each sampled label as above. Use NumPy PCG64DXSM seeded with the vector (20261214, case index, shape index, stream index), zero-based in table order, original then tapered. Reuse the same draws for the amplitude and shift controls. Grouping by label is permitted after drawing the uniforms. Preserve complete sampling code, seed and signed input identity, plus sufficient scalar outputs to reconstruct the comparisons without repeating disk integration. Keep the original amplitude and planar controls on the original shape draws, and the original-variance intercept control on the tapered draws.
5. Integrate the whole disk in log arithmetic on the same fields twice. Split the radial domain at 1 km, the successive powers of two out to 8,192 km, the fitted inner radius where positive and the outer limit $D$. Use Gauss–Legendre integration in $\arcsin(r/D)$ with the exact area Jacobian. Use 8 nodes per interval with 128 equally spaced bearings, then 12 with 256 bearings offset half a step. For log-integral differences over 0.0001, include 20 nodes with 512 bearings and a quarter-step offset. Retain diagnostic discrepancies including the fraction of each resulting posterior affected and maximum over all draws. A failed comparison gets a flag and further checks. No field is removed on account of its size. Use the fine or added resolution as appropriate and compare posterior summaries with the coarse results. Compare trend and basis values on independent nodes to the production API. Run the analytic geometry and translation controls at an absolute log tolerance $10^{-8}$, or report the material reason for any exception, including the kernel’s rounded authalic constant.
6. For each comparison report importance weight diagnostics by stream and pooled, and conditional volume CDF results by analytic normal-mixture integration. Include the 2.5th, 50th and 97.5th percentiles, the four exceedances above and independent-stream ranges. Retain log survival diagnostics, including when linear values round to zero. Large conditional means require rare-event controls and will not be inferred from ordinary draws. Compare the three amplitude-control evidences with their analytic values and quantify simulation error. Flag pooled effective weight count below 1,000, any stream below 200, maximum normalized weight above 1% in the pooled estimate, absolute errors above 0.05 log units for a pooled control evidence, or an across-stream spread above 0.1 log units for a reported quantile. Report absolute tail ranges above 0.005. Even passing is insufficient to establish resolution of a rare event. Do not promote a posterior ordering whose uncertainty is unresolved. Flagged runs stay visible in any extension.

### Interpretation and next decision

This tests the parameterization, amplitude prior and numerical proposal. It does not compare fits using knowledge of the true deposited volume. A separate study should predeclare geographically withheld targets, known-integral controls, volume recovery, treatment of censored observations and independent-shape trials before using those results for any decision. A prior may eliminate one failure while making plausible large deposits too rare, shifting predictions away from the field or inducing inappropriate associations with the footprint. Report those problems explicitly.
