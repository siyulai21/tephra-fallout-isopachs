# What exact evaluations of an analytic model field could identify

This note refines the [field-law argument](FIELD-LAW.md). It concerns an ideal observer with exact, noiseless evaluations of **one coherent regional log-thickness field**. The two probability laws and all training geometry are fixed before selecting the probe locations. No new field evaluation, benchmark score, uncertainty event or survey recommendation follows from this argument.

## The setting

Use the [frozen geometry](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py) and the real-function assumptions in [FIELD-LAW](FIELD-LAW.md). Hold fixed the vent, coordinate chart, scale parameters of the chart, training locations, inner radius $r_0$, local support and opposing variances. The calculation conditions on these choices. A probe does not become a new training row. In particular, adding a probe must leave every basis function, radial knot, prior weight and coefficient law unchanged.

Let $K$ be a closed annulus with $r_0<r_1<r_2<D$ in the equal-area disk, with $D=2\times6371.007180918$ km as in the model taper. Below, the full disk first means $0\le r\le D$. Write $U$ for its connected open interior. Consider the union of all field families restricted to $K$. Index them by $j$, writing each as an affine space

$$
\mathcal A_j=\mu_j+\mathcal V_j,\qquad d_j=\dim\mathcal V_j\le d.
$$

Keep every distinct transported mean, even when the basis is identical. In this model $d=126$ suffices. There is one global intercept, seven radial bands in the angular mean and each of sixteen sine or cosine harmonics, and up to six additional local columns. A zero or dependent column can only lower the dimension. Both amplitudes give the same span. Choices of noise covariance and reading model change distributions of coefficients on a span. They need not produce different spans or field identities.

The means and columns are real analytic on $U$. The radius is positive, the rim factor is positive, the radial steps use their exterior formulas, and all real logarithms and square roots here have positive arguments. Bearing sines and cosines use single-valued Cartesian expressions, so a coordinate cut for an angle causes no break. The spaces are finite in number even though each permits continuously many coefficients.

## Exact finite evaluations on the annulus

A generic probe set here means almost every ordered tuple of locations under joint area measure on $U^n$. Any joint distribution with a density there suffices. A fixed ring, lattice, repeated position or single radial transect can be exceptional. No result here asserts that a particular observed or numerical grid meets a rank requirement.

**Rank fact.** Given $m$ linearly independent real analytic functions on $U$, almost every $n\ge m$ locations distinguish all their linear combinations. The evaluation vectors span $\mathbb R^m$, since otherwise a nonzero vector orthogonal to all evaluations gives a dependence. Some $m$ locations thus give a nonzero determinant. The determinant of the first $m$ rows is real analytic on connected $U^m$, so its zero set has area-product measure zero. For the latter fact, at each zero some derivative of finite order must be nonzero, by analyticity and connectedness. Taking a derivative of one order less gives a function that vanishes there with nonzero gradient. The original zero set lies in a countable union of these regular zero sets over derivative indices, each locally a hypersurface. The empty basis needs no samples. Equality on $U$ extends to $K$ by continuity.

Two consequences use different quantifiers.

1. **Any fixed pair of laws needs at most 127 exact evaluations** to preserve its total variation on the annulus. Fix one field $f$ first. For any $j$ containing $f$, generic evaluations invert the restriction on $\mathcal A_j$ by the rank fact. For any $j$ excluding $f$, augment a basis of $\mathcal V_j$ by $f-\mu_j$. These $d_j+1$ functions are independent. With $n\ge d+1$, almost every probe tuple rules out a match to this family. Taking the finite intersection over families makes the field unique at this fixed $f$. Now integrate the exceptional sets against the sum of the two fixed laws. Fubini gives uniqueness almost surely under both laws for almost every fixed tuple. The rank and membership events are Borel, since one can test them with minors and residuals of finite matrices.
2. **At most 252 generic exact evaluations suffice simultaneously for every field** in the annular union. For each pair $i,j$ take
   $$
   \mathcal V_i+\mathcal V_j+\operatorname{span}\{\mu_i-\mu_j\}.
   $$
   Every field difference for that pair lies in this space. The two correction spaces share the constant function, so its dimension is at most $2d$. Include $i=j$. Almost every tuple of $n\ge 2d$ locations is injective on all these difference spaces at once. The explicit mean difference matters. Merely inverting the basis for each model separately could fail to distinguish two offsets.

These are sufficient counts and make no minimality claim. To decode, select the first compatible family in a fixed order and solve its full-rank affine system. Return a fixed default off all images. Membership in a finite-dimensional affine space is Borel, and the inversions are continuous on each image. Ambiguity between coefficient or covariance labels can remain even when the decoded function is unique.

For two fixed laws $P_K,Q_K$ on the annular fields and the generic evaluation map $E$, the measurable decoder recovers the field almost surely under both laws. Applying contraction of total variation to evaluation and then to decoding gives

$$
\|E_*P_K-E_*Q_K\|_{\rm TV}=\|P_K-Q_K\|_{\rm TV}.
$$

This does not require a density on coefficients. It applies to field distributions, including a distribution supported on finitely many fields.

## When does the whole disk follow?

With common geometry, exterior values determine the entire field **for every member of this model union**. First use [separation of transports](FIELD-LAW.md#1-the-angular-terms-determine-the-directional-dilution). Fields agreeing on $K$ must have the same transport $\tau$ after combining the identical isotropic labels. Every nonconstant angular harmonic of their difference has a real analytic radial expression on $0<r<D$, since only the angular mean uses the inner continuation. Hence those harmonics agree everywhere.

Set $x=r^2$, $y=h^2=x(1-x/D^2)/(x+s^2)$. With the variance polynomials $T_p,W_p$ in [FIELD-LAW](FIELD-LAW.md#3-a-remaining-dipole-cannot-be-hidden-in-the-correction), the exterior angular mean difference is

$$
a+\sum_{p=1}^2 N_p(x)f_p(x),\qquad
N_p(x)=\sqrt{T_p(y)/W_p(y)},\qquad
f_p(x)=\sum_{i=1}^7 c_{pi}\frac{x}{x+b_i^2}.
$$

Combine columns of the same power before differencing, absorbing amplitudes and constant spectral factors into $c_{pi}$. Extend this **exterior expression** analytically toward zero. Its zero limit forces $a=0$. If only one power occurs, its $f_p$ vanishes on an interval. If both occur with nonzero rational functions, the following identity would hold as rational functions of $x$:

$$
\left(\frac{f_2}{f_1}\right)^2
=\frac{T_1(y)W_2(y)}{T_2(y)W_1(y)} .
$$

But the right side has a simple pole. To see this, $T_2(-t)=1-t+t^2/16-t^3/81$ decreases strictly and changes sign between $t=1.05$ and $1.06$, where $T_1(-t)=1-t+t^2/4-t^3/9>0.08$. Both wrapped polynomials are nonzero on this interval by the check below. For $x>D^2$ the rational function $y(x)$ decreases with strictly negative derivative from zero to $-\infty$. Thus $T_2(y(x))$ has a simple zero at some such $x$. This use of a rational identity requires no field beyond the rim. A rational square has even pole orders, a contradiction.

It follows that both $f_p$ vanish. The distinct simple poles at $-b_i^2$ force all $c_{pi}=0$. The same coefficients generate the interior continuation, so that part also agrees. Continuity supplies the vent, knot and rim. Even at an intersection of the angular powers there is only one full extension. It is Borel by solving on the first compatible family in finite dimension. Consequently $\|P-Q\|_{\rm TV}=\|P_K-Q_K\|_{\rm TV}$ for any two full-disk laws on the stated model. Combined with the finite-evaluation result this transfers the complete-versus-packet comparison to generic ideal evaluations. This argument needs no coefficient density. Label-wise claims distinguishing the two powers still need the separate assumptions of [FIELD-LAW](FIELD-LAW.md#4-angular-power-and-conditioning).

The equal-area radius computed from the Earth ellipsoid extends slightly beyond this rounded $D$. The clipped rim factor is zero on that final sliver. All directional correction terms then vanish. Since the transported means already match and the radial-mean coefficients agree, the same conclusion includes that sliver. The probe annulus stays strictly below $D$.

### Exact check of the pole

Write $q_p=\exp(-\sigma_p^2/2)$. Then $W_p(y)/W_p(0)=1+2\sum_{m=1}^8 q_p^{m^2}y^m$. The matched angular second moment $n/d$ gives the equation $F(q_p)=0$ for

$$
F(q)=2\sum_{m=1}^8 (d m^2-n)q^{m^2}-n .
$$

The second moment increases strictly with $\log q$ since its derivative is the variance of $m^2$ under the normalized spectrum. The table gives outward inequalities at rational endpoints. For the final column bound each positive and negative term separately over the indicated $q$ range and $1.05\le t\le1.06$.

| Power | $n/d$ | $[q_-,q_+]$ | $F(q_-)$ | $F(q_+)$ | $W_p(-t)/W_p(0)$ |
|---|---|---|---|---|---|
| 1 | $108/85$ | $[0.674,0.675]$ | $<-0.777$ | $>0.369$ | $<-0.010$ |
| 2 | $1764/2689$ | $[0.466,0.467]$ | $<-6.92$ | $>3.15$ | $>0.111$ |

[Regression tests](../../../../tests/test_calibration_probes.py) verify these inequalities with rational arithmetic. They also check that the normalized squared spectral coefficients returned by the implementation lie inside the same termwise bounds. This check treats the evaluated coefficients as fixed real constants. It cannot guarantee exact field evaluation in floating point.

### Changed knots or coordinates

**This extension need not hold for two different geometries.** For instance keep the same isotropic transported mean, choose the same outer basis, and vary just the positive knot $r_0$. Use a single angular-mean band with a nonzero coefficient. Its exterior radial step is identical for both fields. At the vent the continued step is proportional to $(r_0^2/(r_0^2+b_i^2))^3$. Distinct knots give two different full fields with identical outer restrictions. Even all exterior evaluations cannot distinguish their point masses. For changed charts one must also specify which physical points are common to the two fields.

For finitely many possible knots with a shared disk and coordinate system, one can instead take a positive-width probing annulus in **each** open radial region cut by those knots. In each region all the expressions are analytic. Generic evaluations there identify the restriction by the preceding finite-space argument, with $2d$ locations per region sufficient simultaneously. Analyticity on that connected region then determines it throughout, and continuity supplies the boundaries. No single annulus covers arbitrary changes in the model or recording process.

## Why the ideal result is insufficient for survey planning

On the generic $2d$-probe tuple there is some finite inverse stability constant on each difference span by equivalence of finite-dimensional norms. The maximum over pairs can be extremely large. Even the positive distance between two disjoint affine transport families in this fixed setting gives no numerical lower bound at an actual resolution without evaluating the margin. The two powers can have zero separation.

As a limiting observation, let a **common** sequence of recording rules on the exact evaluation vectors tend to identity in probability under each law. Rounding with mesh tending to zero or additive errors converging to zero qualify. Total variation after recording cannot increase. It also cannot stay strictly below the ideal distance in the limit. The two recorded laws converge weakly to the exact vector laws, and for finite Borel probabilities on Euclidean space the total variation supremum can use continuous functions between zero and one by regularity. Taking each such fixed function and then the supremum gives the matching lower limit.

There is no rate here, no noise tolerance and no demonstrated adequacy of any practical sample size. Actual logged thicknesses include heterogeneous measurement errors, censored data and local variability. They are used to train a model and often change its geometry. The exact functions in this argument describe a mathematical model. A comparison of noisy observables, isopachs or integrated volumes requires its own evidence.
