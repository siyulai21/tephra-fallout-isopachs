# How much of the model change survives in a single regional field?

**Post hoc mathematical note, 14 December 2026.** This argument arose after the [probability comparison](design.md) was registered. It leaves its calculations and thresholds unchanged. It concerns the two original and planar-normalized posterior laws **before** selecting or sampling components.

For these three surveys the total variation distance of the complete labelled states equals that of their exact coherent log fields on any exterior annulus. The volume alone strictly reduces that distance. With the model and data held fixed, 121 generic unrounded, noiseless exterior evaluations suffice for equality. At 120 or fewer generic evaluations the distance is strictly smaller. These are statements about mathematical probability laws. They give neither a useful lower limit on the size of the reduction nor a recommendation for a field survey.

## The likelihood ratio

Keep exactly the common coordinates, likelihood and notation of the [design](design.md#a-common-likelihood). Label $i$ specifies all discrete choices, including the transport, angular power, amplitude and reading covariance. The regional coefficients $\beta$ include the standardized intercept $\beta_0$ with basis column 4. Let $P,Q$ denote the joint posteriors under the original and normalized transports. Include the unobserved completions of bounded readings. Normalization changes the prior on $\beta$ within label $i$ from $N(0,I)$ to $N(-u_i e_0,I)$ where

$$
u_i=\frac{\alpha s}4(1-\sqrt{1-e^2}),\qquad
\alpha=\frac{1}{L(1-e)}.
$$

Here $s$ is source scale, $L$ the reach and $e$ eccentricity. All labels use their same prior masses in the two models. Given the common coordinates the log field and the observation likelihood agree, including any constraint on latent readings. With marginal likelihoods $Z_P,Z_Q$,

$$
W=\frac{dQ}{dP}=\frac{Z_P}{Z_Q}
      \exp(-u_i\beta_0-u_i^2/2).
$$

Both likelihoods are finite and positive. Within each positive-prior label, the posterior coefficient density is positive everywhere. In fact the reading covariance conditional on the coefficients includes independent noise of strictly positive variance on every row. Thus the exact observations have positive density, and the additional upper limits and positive-width intervals have positive conditional mass for every finite coefficient vector. This also holds with repeated coordinates. The argument does not require independent *marginal* observations. The particular convex-event inequality in the design is unnecessary for this identity.

The two positive measures $(W-1)_+\,dP$ and $(1-W)_+\,dP$ each have mass $\operatorname{TV}(P,Q)$. If $W$ is measurable from an output, its event $W>1$ attains that same distance on the output. Conversely, if the pushforwards of these positive measures overlap, their difference loses variation. For instance, if both contain positive densities on the same open interval, the integral of the lesser of those densities is strictly positive. This proves a strict loss without needing to find the best output classifier.

## Recovering the ratio on an annulus

Use the [frozen geometry](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py) as a real function with the model's fixed positive constants. Keep the vent, chart, angular variances and inner knot $r_0$ identical in both laws. Let $D=2\times6371.007180918$ km be the taper diameter in the formula. Take the closed equal-area annulus $K$ at $r_0<r_1\le r\le r_2<D$, with $r_1<r_2$, inside the physical disk. The outcome is one regional log field in $C(K)$ with the sup norm. Observation scatter and local preservation effects enter the likelihood only. There is no additive source layer in the outcome.

In the common coordinates all possible outputs belong to a finite union of affine spaces

$$
\mathcal A_i=\mu_i+B_i\mathbb R^{k_i}
$$

with the original transported log mean. The [separation proof for the original geometry](https://github.com/siyulai21/tephra-fallout-isopachs/blob/afc2673ef640c85cb6f873a1e487a60cfa4bf2ae/comparisons/wrapped-angular-covariance/calibration/screen/FIELD-LAW.md) applies to exactly these spaces. It proves that distinct transports have disjoint field sets after identifying isotropic aliases. In particular, angular dilution is identified from its polynomial in the directional cosine, scale and attenuation from the radial logarithms, and a remaining dipole cannot be absorbed by the wrapped correction. The proof covers a vanishing opposing-ray variance as well as a constant dilution. Only $u_i$ is needed here. All isotropic aliases have $u_i=0$. Varying angular power, amplitude or reading covariance at the same transport preserves $u_i$, even at an intersection of coefficient spaces. A label of zero prior mass can be omitted under both laws.

To recover the other factor in $W$, fix any bearing. Continue **the exterior formulas** in radius along that bearing for $0<r<D$. Write $q=\sqrt{r^2+s^2}$, $c=s/q$, $R=\sqrt{1-r^2/D^2}$, $h=rR/q$, $X$ for the cosine relative to the transport bearing, $d=1-hX$, $H=e/(1-e)$ and $U$ for the fixed opposing variance. The transported log mean is

$$
\log 100+\log(1+\alpha q)-\log(1+\alpha s)-3\log(q/s)
-\alpha(q-s)+\alpha e rRX
-3\log(1+U H c(1-c)d^3/8)-3\log(1+B d),
$$

where $B=0,Hc(1-c)$ or $H(1-c)$. All denominators and logarithm arguments are positive on this open interval. As $r\downarrow0$, $c\to1$, $h\to0$ and every nonconstant contribution to this expression vanishes. The exterior radial columns contain $r^2/(r^2+b_j^2)$ for the seven positive band lengths $b_j$. Their common spectral multiplier is a positive square root of a quotient of two positive polynomials in $h^2$ with positive constant terms. The angular columns additionally carry powers $h^m$ and bearing factors. They all vanish in the limit. The three surveys have zero local directional support, so no local columns enter. The remaining column is the constant 4.

All these exterior expressions are real analytic on $0<r<D$. Two representations agreeing on $K$ agree on the entire open radial interval by uniqueness of analytic continuation. Their common exterior limit is $\log 100+4\beta_0$. This determines $\beta_0$ independently of any nonuniqueness of the other coefficients. **The limit need not equal the model's actual vent value.** The implemented interior continuation modifies radial transitions below $r_0$.

There is no need to perform analytic continuation on an arbitrary element of $C(K)$. Each $\mathcal A_i$ is closed, being finite dimensional. On the union select the first containing affine space in a fixed order, a Borel choice. On that space choose once and for all an independent subset of the columns spanning its direction space. The corresponding coordinate inverse after subtracting $\mu_i$ is continuous in the relative topology. Set unused coefficients to zero. No such spanning subset can omit the intercept, by the exterior limit. This constructs a Borel version of $u_i$ and $\beta_0$, hence of $W$. Extend arbitrarily off the union. It follows that

$$
\operatorname{TV}(P|_K,Q|_K)=\operatorname{TV}(P,Q),
$$

where the left laws are the images under the map from a state to its log field on $K$. The same holds on the whole disk by restriction, or for the exact positive thickness field by pointwise logarithms. This is special to this change of prior. A labelled variation lower bound generally has no such implication for an output.

## Why an integral strictly loses variation

Take any one positive-prior label with $u_i>0$. At that label $W>1$ precisely when

$$
\beta_0<c_i,\qquad c_i=\log(Z_P/Z_Q)/u_i-u_i/2.
$$

Thus both signs occur on open half-spaces. Choose a coefficient $\gamma$ of one scalar radial transition and write the remaining coefficients other than the intercept as $\xi$. Its column $b(x)$ is strictly positive almost everywhere on the physical disk. The exterior radial fraction is positive for $r>0$. Below the knot the added cubic in the geometry code is nonnegative. The amplitude and order-zero spectral multiplier are positive throughout.

Use the actual interior continuation when taking the volume. For any fixed finite $(\beta_0,\xi)$,

$$
V(\gamma)=10^{-5}\int \exp\{4\beta_0+f_i(x,\xi)+\gamma b(x)\}\,dA(x)
$$

is a smooth strictly increasing function of $\gamma$ with strictly positive derivative. Here $f_i$ contains the remaining terms. Bounded continuous columns on the finite disk justify differentiation. Dominated convergence gives the limit zero as $\gamma\to-\infty$. A positive-area patch with $b$ bounded away from zero gives divergence as $\gamma\to+\infty$. Thus changing variables from $\gamma$ to $V$ gives a positive joint density on every open subset of $(0,\infty)\times\mathbb R^{k_i-1}$ in $(V,\beta_0,\xi)$. Integrating either positive measure above over its corresponding open half-space gives a density positive almost everywhere on $(0,\infty)$. Consequently

$$
\operatorname{TV}(P_V,Q_V)<\operatorname{TV}(P,Q).
$$

The argument allows even an arbitrarily small reduction. It does not compare volume quantiles or unbounded expectations.

## Finite exact probes and noisy predictions

At one radius in $K$, changing $\gamma$ can compensate any change in $\beta_0$ around the whole circle since $b$ is a positive constant there. For instance a single noiseless log thickness has a positive density on all of $\mathbb R$ from either half-space by the same change of variables. A full ring also loses variation, since the pushforwards onto the effective constant $4\beta_0+\gamma b$ and the remaining coefficients have overlapping positive densities before evaluating the ring. For any finite collection of new predictions with an additive nonsingular Gaussian noise law conditional on the state, the kernel has an everywhere positive density. Integrating it against the two nonzero measures again gives strict loss. These statements concern fresh observations made with the same kernel in both laws. An observed training reading retained in the state is a different output.

There is a sharper distinction for **generic exact** exterior probes. Generic means almost every ordered tuple under product area measure. Keep the training geometry and laws fixed independently of these locations. Let $k=120$. With no local columns each direction space has exactly $k$ independent functions. There is the constant intercept, seven radial transitions and seven transitions for each sine and cosine through order eight. At fixed harmonic and phase divide out the common positive radial multiplier on the annulus. Independence of the seven fractions follows by comparing the simple poles of $x/(x+b_j^2)$ at $x=-b_j^2$ for $x=r^2$. Different harmonics separate by Fourier uniqueness. The intercept is independent by the exterior limit.

These functions and means are real analytic in Cartesian coordinates on the connected open annulus. Bearing functions are polynomials in the sine and cosine of bearing there. For any $m$ independent analytic functions, almost every ordered $m$-tuple gives an invertible evaluation matrix. Indeed evaluation vectors span $\mathbb R^m$ by independence. Some determinant is therefore nonzero and its zero set as a nontrivial real analytic function has measure zero.

* At $k+1$ probes fix one field $f$ first. Generic evaluations invert the basis of each family containing $f$. In each other family, augment the basis by $f-\mu_i$. This gives $k+1$ independent analytic functions and rules out a match to $f$ generically. Intersect the finitely many full-measure statements and integrate against the sum of the two field laws. Fubini applies since all rank and consistency checks are Borel tests on the evaluation matrices and sampled values. Almost every fixed tuple therefore identifies the full field almost surely under both laws. Selecting the first matching family and solving its full-rank linear system gives a measurable inverse. More probes preserve equality.
* At $k$ probes select two labels with a common basis, $u_i,u_j>0$ and $c_i\ne c_j$. They exist even using just one scale, one positive eccentricity and bearing, the ordinary block, and three different reaches. Those three different $u$ cannot all have the same cut, since prescribing $c$ gives the quadratic $u^2/2+cu-\log(Z_P/Z_Q)=0$. At generic locations the shared square basis matrix $M$ is invertible. As functions of the observed log vector $y$, the two decisions compare $e_0^\mathsf T M^{-1}y$ with $c_i+e_0^\mathsf T M^{-1}\mu_i$ and its analogue for $j$, using sampled means. The cuts differ generically. Indeed the function $\mu_i-\mu_j+4(c_i-c_j)$ tends to a nonzero constant on exterior continuation, whereas all 119 nonintercept columns vanish. Its evaluation augments those columns to rank 120 generically. Both labels have everywhere positive densities for $y$ by invertibility, so the two positive measures overlap on the open slab between the cuts. The distance strictly decreases.
* For fewer probes, almost every tuple extends to one of the preceding generic $k$-tuples by Fubini. Projecting away the additional coordinates cannot increase variation.

The rank argument concerns exact evaluations of **one** sampled field, with a finite-dimensional analytic prior. It supplies no condition number, guaranteed separation on a specified grid, or practical distinguishability from field readings. The probability bounds in the registered experiment require none of these probe-count conclusions.

The [manufactured controls](../../../tests/test_enco_overlap_field.py) check the exterior and interior intercept distinction, nonzero shifts, compensating radial coefficients at a fixed ring or a positive finite sum and the rank conditions in one finite design. The generic result and the continuous-volume argument follow from the proofs above. The finite-family argument draws on the earlier results for [exact probes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/dabd385ba7a860d20d7f244614392174f89af0f8/comparisons/wrapped-angular-covariance/calibration/screen/PROBES.md) and [active directional support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/dabd385ba7a860d20d7f244614392174f89af0f8/comparisons/wrapped-angular-covariance/calibration/screen/PROBE-COUNT.md).
