# Can an angular approximation error survive refinement to the continuum?

The [coherent-field oracle](PLAN.md) uses a finite set of points. A positive error there need not imply a comparable error on a continuous deposit. This follow-up uses **cell averages**, a positive lower bound on the analytic deposit in each cell, and a relaxation of the model's radial constraints. Register it before computing these new quantities. The primary results stay fixed. No fitted survey values enter either calculation.

**Amendment before implementation or calculation.** Independent review of the [first version](https://github.com/siyulai21/tephra-fallout-isopachs/blob/1b57d5674becc0d8f9ef4ae246b5e6906a4aa67e/comparisons/wrapped-angular-covariance/calibration/representation/CONTINUUM.md) found that its dilution table omitted a shared term. In the [registered model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/geometry.py#L217-L231), the cubic correction enters **all three** polar blocks before the two extra terms are formed. This revision adds that correction and its quadrature allowance to both extended blocks. It also distinguishes the rounded model disk radius from the WGS84 radius in the analytic truth. No continuum code or results existed when the discrepancy was identified. The separate finite-grid oracle calls the model directly and already includes both terms.

## Continuous target

Use all four [analytic fields and three inspected layouts](../DESIGN.md), in the same equal-area chart and with the same model settings as the oracle. Write $z=\log(r/1\ {\rm km})$, $t=\log T$ in log centimetres, $\theta$ for bearing, and $V$ for true volume in km³. Define

$$
W(z,\theta)=\frac{10^{-5}r^2 T(r,\theta)}{V},
\qquad E(g)^2 = \int_{-\infty}^{\log D}\int_0^{2\pi} W(t-g)^2\,d\theta\,dz .
$$

Here $r$ and the disk radius $D$ are numerical distances in kilometres. The weights integrate to one by construction. For each transported mean $\mu$ allow a separate Fourier polynomial through order eight on **every** radius. This contains every wrapped correction, regardless of angular power, amplitude, local support, prior radius or posterior weight. Minimize over the registered means using one mean shape and source scale throughout. A secondary calculation through order three tests a narrower angular family. Only order eight gives a lower bound for the full wrapped model.

This target concerns one coherent log field. It imposes no restriction on a map of pointwise mixture medians. It is not a bound on integrated volume.

## Disjoint cells and projection

Use the annulus $2\le r\le1024$ km. Dropping all other radii can only decrease squared error. Partition the annulus into $n$ equal intervals in $z$ of width $h$ and $m$ equal sectors in bearing of width $b$, starting at the true layout orientation. Use $(n,m)=(96,192)$ and $(192,384)$. The fine grid subdivides every coarse cell into four.

On each cell $C_{ij}$ let $w_{ij}=hb\,\underline W_{ij}$ with $0<\underline W_{ij}\le W$ everywhere in that cell. Bars denote **unweighted means** with respect to $dz\,d\theta$ on a cell. Jensen's inequality gives

$$
E(\mu+p)^2 \ \ge\ \sum_{ij} w_{ij} \left(\overline{t-\mu}_{ij}-\bar p_{ij}\right)^2 .
$$

For any admissible $p$, its cell averages in one radial interval belong to the discrete Fourier span on the bearing centres. Indeed, averaging a harmonic of order $k$ in bearing multiplies its value at the centre by $\sin(k b/2)/(k b/2)$. Radial averaging acts only on its coefficients. With arbitrary radial coefficients, the right side therefore admits a computable lower bound by projecting the cell means of $t-\mu$ onto separate weighted Fourier spaces in each ring. Call this projected residual norm $d$. This argument requires no smoothness of the fitted coefficients. For finite error on the annulus the integrals exist because the true log field and the transported mean are bounded there, and $W$ has a strictly positive minimum.

For nested partitions with nondecreasing cell density floors under subdivision, the exact fine $d$ is at least the exact coarse $d$ for each mean. Every fine correction averages to a coarser Fourier correction, and a second application of Jensen gives the result. This fact supplies an independent numerical consistency check.

## Positive density floors

For a pulse of volume $V_j$, gamma shape $p_j$, radial scale $L$, direction $\phi(z)$, angular concentration $k(z)=K r(1-r^2/D^2)/(r+15)$ and $x=r/L$, its contribution to $W$ is

$$
\frac{V_j}{V}\frac{x^{p_j} e^{-x}}{2\pi\Gamma(p_j)P(p_j,D/L)}
\frac{\exp(k\cos(\theta-\phi))}{I_0(k)} .
$$

The gamma factor has its minimum at one of the two endpoints. Bound $k$ below and above by combining the smaller and larger endpoints of each nonnegative factor separately. Write these limits as $k_-,k_+$. Since $\phi$ is monotone, the possible values of $\theta-\phi$ lie in the interval from the left bearing edge minus the larger endpoint direction to the right edge minus the smaller direction. Let $c_-$ be the minimum cosine there, including any interior minimum. Bound the angular factor below by $\exp(\min(k_- c_-,k_+ c_-))/I_0(k_+)$. Sum the products of the pulse floors. The factors can only improve when a cell is subdivided.

## What remains of each transported mean

Remove any constant and first harmonic in bearing from the mean at each radius. All three continuations then have the same angular terms. The model uses $D_{\rm model}=2\times6371.007180918$ km for the spherical taper. Keep the [computed WGS84 disk radius](../../../../src/empirical_isopach/core/earth.py) $D$ in the truth. Write $s$ for source scale, $u=s/\sqrt{s^2+r^2}$, $v=r/D_{\rm model}$, $B=\sqrt{1-u^2}\sqrt{1-v^2}$, $d_0=1-B\cos(\theta-a)$ with transported bearing $a$, and $H=e/(1-e)\le49$. Each surviving term before projection can be written as

$$
M_i=-3\log(1+A d_0^j).
$$

| Dilution block | $A$ for term $M_i$ | $j$ | Full correction $M$ |
|---|---:|---:|---|
| Ordinary polar, $i=0$ | $H U u(1-u)/8$ | 3 | $M_0$ |
| Finite, $i=1$ | $H u(1-u)$ | 1 | $M_0+M_1$ |
| Long, $i=2$ | $H(1-u)$ | 1 | $M_0+M_2$ |

Here $U\in[0,1]$ is the registered upwind variance for that bearing, calculated from the 96 training coordinates. The six reach values differ only in discarded angular orders. Evaluate every one of the 49 eccentricity and bearing pairs, three dilution blocks and four source scales in every layout. A zero coefficient gives the zero term. Keep the full table of 588 templates per layout, including ties. The correspondence to the 882 shapes at any scale uses zero-based index $294\,l+49\,q+i$, where $l$ is the dilution block, $q$ the reach index and $i$ the eccentricity and bearing index. Minimize in registered scale and shape order.

## Cell integration with explicit truncation error

Approximate each unweighted cell mean of $t$ by a tensor product composite midpoint rule with 32 subintervals per axis. Use 12 per axis for $M$. With $a$ subintervals per axis for a function $f$, absolute error of the cell **mean** is bounded by

$$
\epsilon_f=\frac{h^2 C_z + b^2 C_\theta}{24a^2},
\qquad C_x\ge\sup|\partial_{xx}f|.
$$

Apply the one-dimensional midpoint bound in each variable, using positivity and unit mass of the other averaging operator. For a given template and order, account also for an imperfect least-squares solution. On ring $i$ let $X_i$ be the Fourier design with rows multiplied by $\sqrt{w_{ij}}$ and columns in their original trigonometric units. Take $r_i$ to be the weighted residual of the numerical cell means of $t-M$ after multiplying this design by any computed coefficient vector. Set

$$
\hat d^2=\sum_i\lVert r_i\rVert_2^2,\qquad
\rho^2=\sum_i\frac{2\lVert X_i^\mathsf{T} r_i\rVert_2^2}{m\min_j w_{ij}} .
$$

Without the weights the Fourier columns are orthogonal with squared lengths at least $m/2$, so $\sigma_{\min}(X_i)^2\ge m\min_j w_{ij}/2$. The component of $r_i$ in the column space has norm at most $\lVert X_i^\mathsf{T} r_i\rVert_2/\sigma_{\min}(X_i)$ by the singular value decomposition. Thus $\rho$ bounds the extra residual norm above the exact least-squares optimum for these numerical cell means. This additional control was specified in the pre-computation amendment. It does not account for roundoff in evaluating the residual or its inner products. Since orthogonal projection onto the complement is contractive,

$$
\max(0,\hat d-\rho-\epsilon)\le d\le\hat d+\epsilon,\qquad
\epsilon^2=\sum_{ij}w_{ij}(\epsilon_{t,i}+\epsilon_{M,i})^2 .
$$

The left endpoint is also a lower bound on the continuous RMS for that transported mean. **The right endpoint only bounds the discrete projection of the exact cell means.** Minimize the lower endpoints over templates on each grid. For the continuum use the larger of the two grid bounds, retaining both.

### Derivative bounds for the truth

For each pulse let $\ell$ be its log thickness, $r_+$ the upper cell radius, $v_+=r_+/D$, $X=r_+/L$ and $F$ one fourth of the pulse's absolute turn in radians. The direction and concentration satisfy

$$
|\phi'|,|\phi''|\le F,\quad
|k'|\le K_1=K(1/4+2v_+^2),\quad
|k''|\le K_2=K(1/4+5v_+^2)
$$

with derivatives in $z$. These follow by the product rule since $r/(r+c)$ has first and absolute second derivatives at most $1/4$. The first two derivatives of $\log I_0(k)$ with respect to $k$ are a mean and variance of cosine under the tilted angular law, both bounded in absolute value by one. Hence use

$$
|\ell_z|\le P_1=|p_j-2|+X+2K_1+KF,\qquad
|\ell_{zz}|\le P_2=X+2K_2+K_1^2+2K_1F+K(F+F^2).
$$

The second derivative of a log sum of exponentials is the weighted mean second derivative plus the variance of first derivatives. Use $C_z=\max_j P_2+(\max_j P_1)^2$ separately in each radial interval and $C_\theta=\max_j K+(\max_j K)^2$.

### Derivative bounds for dilution

Use $C_z=200$ and $C_\theta=147$ **per nonzero term** $M_i$, zero for an identically zero term. Add the bounds in each dilution block, giving $(400,294)$ for a two-term correction. To see the radial bound, note $v<0.1$, $u'=-u(1-u^2)$, $|(\log A)'|\le2$ and $|(\log A)''|\le2$ when $A>0$. For the last inequalities differentiate $\log(1-u)$ or $\log(u(1-u))$, whose first derivatives are $u(1+u)$ and $2u^2+u-1$. Write $J=(\log B)'=u^2-v^2/(1-v^2)$. Then

$$
|J|\le\frac{1-B^2}{0.99},\quad
|J'|\le2u^2+2v^2/(0.99)^2,\quad
1-B^2\ge\max(u^2,v^2).
$$

Using $d_0\ge1-B$, $B'=BJ$, $B''=B(J^2+J')$ gives $|(\log d_0)'|\le2/0.99<2.1$ and

$$
|(\log d_0)''|\le 2/(0.99)^2+4+4/(0.99)^2+(2/0.99)^2<15 .
$$

For $y=\log A+j\log d_0$, the first two derivatives of $\log(1+\exp y)$ in $y$ are bounded by one and $1/4$. Thus $|\partial_{zz}M_i|\le3[2+3\cdot15+(2+3\cdot2.1)^2/4]<200$.

For $j=1$, the angular logarithm reduces up to a constant to $\log(1-\eta\cos(\theta-a))$ where $\eta=AB/(1+A)\le0.98$. The absolute second derivative is at most $\eta/(1-\eta)$, as seen by expanding the log in cosines with coefficients $-2\rho^k/k$ and $\rho=\eta/(1+\sqrt{1-\eta^2})$. Indeed $2\sum_{k\ge1} k\rho^k=\eta/(1-\eta)$. Multiplication by three gives at most 147. For $j=3$, $A\le49/32$ and $q=A d_0^3$ has $|q_{\theta\theta}|\le24A$ because $0\le d_0\le2$ and both angular derivatives have magnitude at most one. The squared ratio $q_\theta^2/(1+q)^2$ is at most $9 A^{2/3}q^{4/3}/(1+q)^2\le 2^{4/3} A^{2/3}$ by maximizing at $q=2$. Together these give $3(24A+2^{4/3} A^{2/3})<147$.

## Controls and interpretation

* On a manufactured annulus with uniform normalized weight in $z,\theta$, use $t-\mu=z^2+\sin(z)\cos(3\theta)+\cos(9\theta)/4$. Both the order-three and order-eight continuous optima are $1/(4\sqrt2)$ RMS by trigonometric orthogonality. With at least 32 bearings the exact cell projection multiplies this RMS by $\sin(9 b/2)/(9 b/2)$. Check the exact cell formula within $10^{-12}$ and require the numerical midpoint limits to enclose it with the same tolerance.
* Check the simplified angular terms against all registered transported means, scales and continuations on rings of radii 3, 30, 300 and 900 km with 48 bearings. After projecting their difference through order one require maximum absolute residual below $10^{-8}$. Compare the independent analytic log field with the design evaluator on the same rings to $10^{-10}$ absolute. Require the cell density floors to hold at sampled truth quadrature nodes within $10^{-10}$ relative.
* Require positive weights, summed floor mass at most one and nondecrease of density floors under refinement within $10^{-10}$ relative. Require all column-scaled weighted Fourier condition numbers below $10^{11}$. Record $\rho$ for every projection. Check that every coarse lower endpoint lies below the matching fine upper endpoint within $10^{-9}$ RMS, and every order-eight computed residual RMS at or below the corresponding order-three result within $10^{-9}$. For the single pulse require a zero lower endpoint to $10^{-9}$ RMS at both orders. Report vacuous bounds and all failed checks. Withhold a positive claim for any affected case.
* The mathematical inequalities and truncation bounds concern real arithmetic. The software uses binary floating point for elementary functions, the projections, quadrature and checks. No directed-rounding certificate is claimed. Publish both grids, density floor masses, error allowances, component minima and their indices, and the controls. A positive continuum bound concerns the named synthetic field and loss alone.
