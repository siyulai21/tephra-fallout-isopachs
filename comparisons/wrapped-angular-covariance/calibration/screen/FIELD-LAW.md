# What the occupied transport labels say about an entire field

This is a separate mathematical interpretation of the [occupied-label study](OCCUPANCY.md). It leaves the registered strata, calculations and uncertainty limits unchanged. It concerns the exact real-valued regional log field at **all points** of an annulus. It does not rate maps of pointwise medians, noisy field measurements, contours or volume estimates.

## Claim and scope

Fix a survey and its vent, latitude, surveyed coordinates, continuation and inner radius. Use the [frozen wrapped model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py) with either local-direction or its crosswind-polar fallback. Use the same continuation in both probability laws. The 29 reference packets have only the regional field. No additional source, preservation noise, observation error or illustration-bank fit is included in the output of this calculation.

Let $K$ be any closed annulus of positive radial width with $0<r_1<r_2<D$, using physical equal-area polar coordinates in kilometres and the model's $D=2\times6371.007180918$. Regard the formulas as real functions, with the stored positive parameters held fixed. No rounding, gridding or error in function evaluation is included. Use nominal eccentricities and common bearing directions in the trigonometric formulas. The support statement also allows any fixed opposing variances $U_a\in[0,1]$, including zero.

Write $\tau=(s,L,e,a,b)$ for source scale, reach, eccentricity, bearing and dilution block. When $e=0$ all three blocks coincide and the bearing is immaterial. Identify those labels. This is the **transport** resolution in the registered calculation. For each angular power $p=1,2$ let

$$
\mathcal A_{\tau,p}=\{\mu_\tau+B_{s,p}\beta:\beta\in\mathbb R^k\}\ \subset C(K),
\qquad
\mathcal A_\tau=\mathcal A_{\tau,1}\cup\mathcal A_{\tau,2}.
$$

Either amplitude gives the same set since it rescales the radial transition columns by a nonzero number. The global intercept and any local columns are included. The covariance parameters of preserved beds and the actual or simulated readings affect the coefficient distribution but leave the affine set unchanged.

**Different transport labels have disjoint $\mathcal A_\tau$.** This includes labels with very similar spatial patterns. The two angular powers within a transport label also yield mutually singular laws when the coefficient distributions have densities. Their affine sets intersect, however.

Let $P_G$ be the law of one coherent log field under the complete joint posterior in the registered calculation. Let $Q_G$ be the field law from the occupied identities of the actual archived posterior, with their positive weights, using the same real-valued field formulas. Sum the weights of all occurrences of a label, including repeats within and across the two scrambled populations. The entries of the stored posterior can be taken as parameters of a mixture. Equality of coefficients, scramble independence and accuracy of the weights are unnecessary. With $S$ the transport labels of positive packet weight,

$$
\|P_G-Q_G\|_{\rm TV}=\sup_E|P_G(E)-Q_G(E)|
\ \ge\ P(\tau\notin S)=\delta_{\rm transport}.
$$

Indeed take $E=\bigcup_{\tau\notin S}\mathcal A_\tau$. All these sets are Borel since finite-dimensional affine subspaces of $C(K)$ are closed in sup norm. The complete law gives $E$ the stated mass and the packet gives it zero. More generally, taking the union over labels with $P(\tau)>Q(\tau)$ gives a lower bound of $\tfrac12\sum_\tau|P(\tau)-Q(\tau)|$. The registered study estimates only the missing-label probability. This argument **does not** give the full-component or regional-prior loss as a field-law lower bound. The two amplitudes, for instance, can have different labels and the same support.

The probability identity concerns the model in real arithmetic. The separate numerical study estimates $\delta_{\rm transport}$. A simulation lower limit transfers on exactly its original event, with no additional statistical comparison or resampling. No directed-rounding guarantee follows for numerical evaluation of a posterior or a field.

## 1. The angular terms determine the directional dilution

Suppose two fields agree on $K$. Write

$$
x=r^2,\quad q=\sqrt{x+s^2},\quad u=s/q,\quad R=\sqrt{1-x/D^2},
\quad h=rR/q,\quad \alpha=[L(1-e)]^{-1},\quad H=e/(1-e).
$$

Here $0<h<1$ and $0<u<1$. Set $X=\cos(\theta-a)$, $d=1-hX$, $A=H U_a u(1-u)/8$. Let $B=0,H u(1-u),H(1-u)$ for the ordinary, finite and long blocks respectively. The dilution polynomial is

$$
P(X)=(1+A d^3)(1+B d).
$$

Both extra blocks include the common cubic term. The transported log mean is

$$
\mu_\tau=\log100+\log(1+\alpha q)-\log(1+\alpha s)
 -3\log(q/s)-\alpha(q-s)+\alpha e\,rR X-3\log P(X).
$$

At fixed radius all terms of the two log fields, apart from the logarithms of the dilution polynomials, are trigonometric polynomials through order eight. Thus $\log(P_1/P_2)$ is a finite trigonometric polynomial. This requires the ratio to be constant in angle. To see why, write $z=\exp(i\theta)$, $F=P_1/P_2$ and let $J$ be the Laurent polynomial for its logarithm on the circle. The factors are strictly positive on the circle. Differentiation there gives $F'/F=J'$ as a rational identity. The logarithmic derivative of a rational function has at most a simple pole at zero and is $O(1/z)$ at infinity. Any negative power in $J$ violates the first restriction and any positive power violates the second. Thus $J$ is constant. This argument works separately at every radius.

If one $P$ is constant in bearing then both equal one, a case handled below. Otherwise $P$ strictly decreases with $X$, so its unique angular minimum identifies $a$ modulo $2\pi$. In particular opposite bearings cannot be interchanged. With a common bearing the polynomials in $X$ are proportional. The possibilities are as follows.

* If $A>0$ there is one conjugate pair of nonreal roots. If $z_*$ is either, then $\Re z_*+|\Im z_*|/\sqrt3=1/h$, and $|\Im z_*|=\sqrt3 A^{-1/3}/(2h)$. Thus both have the same $h$ and $A$, hence $s$ and $H$ since $U_a$ is common and positive. Cancelling the common cubic factor shows that $B$ must be the same, by evaluating the remaining polynomial at $d=0$ first. For $H>0$ the three $B$ values are distinct.
* A nonconstant $P$ without nonreal roots has $A=0$, $B>0$. Its normalized linear coefficient in absolute value is $B h/(1+B)$. Equality on a radial interval extends to $0<r<D$ by real analyticity. As $r$ approaches zero the coefficient is $H r^3/(2s^3)+O(r^5)$ in both extra blocks. The registered scales differ by factors of at least four. The ratio of largest to smallest positive $H$ is $49/1.5<4^3$. Thus this leading coefficient identifies both $s$ and $H$. Then the linear coefficient identifies $B$ and the block. This case would have zero prior weight for the extra blocks at $U_a=0$, but it need not be assumed away.

In every case the two $P$ agree exactly, so the dilution terms cancel. Nonconstant cases have already identified everything except the reach.

## 2. The radial logarithms determine scale and attenuation

At fixed bearing the remaining basis functions are algebraic functions of $x$. Indeed the radial transitions are rational in $x$ and the wrapped spectrum normalization is a square root of a rational function of $h^2$. The local terms use only products, sums, integer powers and square roots of rational functions. The constant intercept presents no exception. If a transition changes formula at the first measured radius, restrict to any open subinterval avoiding that one point. All these statements remain true when local support vanishes.

Equality of log fields therefore requires the following expression to be algebraic on that interval, up to an additive constant:

$$
J(x)=\log(1+\alpha_1\sqrt{x+s_1^2})-\log(1+\alpha_2\sqrt{x+s_2^2})
-\tfrac32\log(x+s_1^2)+\tfrac32\log(x+s_2^2).
$$

Such a function satisfies a nonzero polynomial relation $\sum_j c_j(x)J(x)^j=0$ with polynomial coefficients. The relation itself extends by real analyticity to $x>-\min(s_1^2,s_2^2)$. There is no need to extend the original basis functions. If the scales differ, $J$ diverges logarithmically at the lower endpoint. That is impossible for this relation. Factor out the smallest common vanishing order of the coefficients there, then divide by the highest power of $J$ whose coefficient has a nonzero endpoint value. The limiting identity would set that nonzero value equal to zero, since any positive power of the endpoint distance dominates any fixed power of a logarithm.

Consequently $s_1=s_2=s$. Substitute $x=q^2-s^2$ in the relation. The two radial $\log q$ terms now cancel. The remaining log difference is analytic for $q>-1/\max(\alpha_1,\alpha_2)$. If $\alpha_1\ne\alpha_2$ the same logarithmic divergence argument at that endpoint gives a contradiction. Thus $\alpha$ agrees. Where $e$ has been determined, $L$ follows immediately.

## 3. A remaining dipole cannot be hidden in the correction

It remains to distinguish constant dilution $P=1$. This includes isotropic transport and the ordinary anisotropic block at $U_a=0$. Consider each of the sine and cosine coefficients at angular order one after cancellation. Divide by $rR$. The remaining advective coefficient difference is a constant $c$, one coordinate of the difference of the two vectors $\alpha e(\cos a,\sin a)$. For the fields to agree, $c$ must be a sum of terms of the following forms, each with real constant coefficients:

$$
f_p(x)=\frac{C_p(x)}{\sqrt{x+s^2}}
  \sqrt{\frac{T_p(h^2)}{W_p(h^2)}},\qquad
f_0(x)=c_0\left(\frac1{\sqrt{x+3^2}}-\frac1{\sqrt{x+s^2}}\right)
  \frac{48}{\sqrt{x+48^2}} .
$$

Here $C_p$ is a linear combination of $x/(x+b_i^2)$ for the seven fixed bands, so is bounded at infinity. The positive-coefficient polynomials $T_p(z)=1+\sum_{m=1}^3 z^m/m^{2p}$ and $W_p(z)=\sum_{m=0}^8 w_{p,m}^2 z^m$ are the reference and wrapped variance normalizations, with positive wrapped spectral weights $w_{p,m}$. If no local term is active set $c_0=0$.

Split $f_0$ into its two summands. Each summand $v_j$ in the resulting expression has a square rational in $x$ that tends to zero at infinity, using $h^2=x(1-x/D^2)/(x+s^2)$ and the degrees three and eight. Form the product

$$
\prod_{\epsilon\in\{-1,1\}^k}\left(c-\sum_{j=1}^k\epsilon_j v_j\right).
$$

This expression is even in each summand, hence rational in $x$. One factor vanishes throughout a real interval. The rational identity is therefore zero and taking its limit at infinity gives $c^{2^k}=0$. This is an algebraic argument. The model itself is used only for $0<r<D$, with no extrapolation beyond the antipode. The vector difference must vanish. Since $\alpha>0$ is known, both eccentricities agree and the bearing agrees whenever the eccentricity is positive. The only remaining ties are precisely the isotropic aliases already combined. This proves disjointness.

## 4. Angular power and conditioning

For fixed $\tau$, the order-eight cosine coefficient as a function of $x$ has random part in the space

$$
h^8\sqrt{T_p(h^2)/W_p(h^2)}\,\mathcal V,\qquad
\mathcal V=\operatorname{span}_{i=1}^7\{x/(x+b_i^2)\}.
$$

The positive constant scale factors do not change the span. The radial functions in $\mathcal V$ are independent by their distinct simple poles. These two seven-dimensional spaces are different. Otherwise multiplication by the positive ratio of the two normalization factors would map $\mathcal V$ into itself. Iterating on a strictly positive element forces a polynomial with constant coefficients to vanish on the whole range of the ratio, so continuity would force the ratio to be constant.

In fact it is nonconstant. The logarithmic derivatives of $T_p$ at zero both equal one. Those of $W_p$ equal $2\exp(-\sigma_p^2/2)$, with different widths $\sigma_p$. The model matches the angular second moments of its wrapped spectra to those of the two reference spectra. The latter are $\sum_{m=1}^3 m^{2-2p}/(1+\sum_{m=1}^3 m^{-2p})$, which differ for $p=1,2$. A common width could not match both. Thus the squared ratio has nonzero derivative at zero as a function of $h^2$. The rational function $h^2(x)$ varies on any radial interval of positive length. The two order-eight spaces have a proper intersection in each.

The complete model has a Gaussian prior with positive density on all coefficients. At any finite coefficient vector the point or mixed-event likelihood is positive and finite. In particular the independent observation variance is positive in every covariance group. Conditional on exact readings every event rectangle of positive width has positive probability. The coefficient posterior is therefore absolutely continuous, even with bounded data. For a packet with completed finite readings the same conclusion holds for the conditional Gaussian update. Its covariance is positive definite in the mathematical model, since the independent and local reading covariance $N$ is positive definite and the update is $(I+B^\mathsf{T}N^{-1}B)^{-1}$. A finite nonnegative mixture preserves absolute continuity. This last assertion would require a separate numerical check for any implementation that clips eigenvalues, stores only a finite draw bank or rounds coefficients onto a lattice.

A density on coefficients projects to a density on each seven-dimensional space. After the common deterministic order-eight term is subtracted, the proper intersection has probability zero under either power. Thus the conditional coherent-field laws with the two powers in the complete posterior are mutually singular.

For a label $\ell=(\tau,p)$ define $E_\ell=\mathcal A_{\tau,p}\setminus\mathcal A_{\tau,3-p}$. These events are disjoint. The density argument gives $P_G(E_\ell)=P(\ell)$. Even if a packet has coefficient mass exactly on an intersection, $Q_G(E_\ell)\le Q(\ell)$ because only the packet entries with that label can contribute. It follows by taking the union over labels with $P(\ell)>Q(\ell)$ that

$$
\|P_G-Q_G\|_{\rm TV}\ \ge\ \tfrac12\sum_\ell|P(\ell)-Q(\ell)|.
$$

Here a density is required only for the **complete** posterior. An arbitrary distribution of coefficients in each occupied packet component suffices, provided the same field formulas are evaluated exactly. The original support bound uses only $\tau$ and needs no density argument.

## Why this does not rank maps

The distinguishing event uses exact identities on a continuum. Two real numbers separated by an arbitrarily small $\epsilon$ already give two point masses at total variation distance one. The same instability occurs for disjoint affine spaces. A sufficiently rich set of exact, noiseless evaluations could also distinguish some or all spaces. No such separation margin has been established at any specified sampling pattern or numerical precision.

Under a common measurement or plotting rule, total variation can decrease. A lower bound before that operation need not be a lower bound after it. Neither a practical thickness discrepancy, an isopach displacement nor a volume error follows from this result. A comparison of reconstructed maps still requires separate predictive, geometric and integrated checks under observable losses.

The [regression tests](../../../../tests/test_calibration_field_law.py) compare the factorization with all 882 means at each scale, include zero opposing variance and opposite bearings, and check the conjugate-root formula, linear degeneracy, spectrum factors, active and inactive local terms, the constant intercept and the conditional Gaussian covariance. These checks exercise the implementation. The mathematical argument supplies the separation claim.
