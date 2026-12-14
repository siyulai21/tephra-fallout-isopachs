# Does a single set of plausible-size coefficients leave a continuous log-thickness discrepancy?

The [finite-grid study](PLAN.md) found a difference between adjusting the angular shape independently on each circle and using one vector of coefficients over the disk. The [angular continuum study](CONTINUUM.md) relaxes radial constraints. Here we retain them and bound the approximation error over the continuous disk **for a specified coefficient ball**. This supplement leaves the previous studies unchanged. Register the formulas, controls, comparisons and thresholds before generating its results. Use no fitted values.

## Target, support and missing areas

Use the same [analytic fields](../DESIGN.md), 12 inspected layouts, 96 station coordinates per layout, WGS84 chart at 47°, and [candidate-enabled source](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab). The coordinates fix the inner radius, opposing variances and local support. The target is the normalized continuous error $E(g)$ in [CONTINUUM.md](CONTINUUM.md#continuous-target). In log radius $z=\log(r/1\,\mathrm{km})$ and clockwise bearing $\theta$ its square is the integral of $(t-g)^2$ against $W=10^{-5}r^2\exp(t)/V$, with $t$ log centimetres and $V$ true volume in km³.

For each of the three continuation modes minimize over $g=\mu+B\beta$, with one source scale, mean shape including dilution block, angular power and coefficient vector across the disk. Include all four scales, 882 mean indices and both powers in the registered order. Use amplitude two. At this amplitude halving the coefficients of the seven radial transitions in every harmonic reproduces the corresponding amplitude-one field without increasing the norm. Include every intercept, null and local column when counting $p$ coefficients. Use $R=\sqrt{\chi^2_p(0.999)}$ and require $\|\beta\|_2\le R$. This ball contains 99.9% of the standard Gaussian coefficient prior in each component. The bound makes no assertion about posterior occupancy, unrestricted coefficients, mixtures of fields, a map of pointwise medians, a particular survey recovery or volume error.

Start with $2\le r\le8192$ km. Partition it into $(n,m)=(128,192)$ and $(256,384)$ equal intervals of log radius and bearing, starting at the layout orientation. Omit every radial interval whose lower edge lies below the training-derived inner radius. Write $r_*$ for the smallest retained radius on each grid. This ensures all basis radial steps here are outside the inner continuation. Report each of the following portions of the normalized true volume separately.

* The disk through $r_*$ contributes $F(r_*)$.
* The annulus used in the calculation contributes $F(8192)-F(r_*)$.
* The exterior through the WGS84 rim contributes $1-F(8192)$.

Use the analytic gamma-mixture fraction $F$, and retain the actual $r_*$ and sums of the lower cell masses. Dropping the inner and outer contributions to the squared error is valid by nonnegativity. Neither zero error nor observation support in the omitted regions is assumed. Keep the **full-disk normalization**.

## Cell objective and a residual witness

Use the same positive density floors $w_{ij}=hb\,\underline W_{ij}$ and unweighted $dz\,d\theta$ cell averages as in [the angular calculation](CONTINUUM.md#positive-density-floors), with $h$ and $b$ the cell widths in $z$ and bearing. Let $W_c$ be the diagonal matrix of these masses. Jensen's inequality gives

$$
E(\mu+B\beta)\ \ge\ \|x_*-D_*\beta\|_2,\qquad
x_*=\sqrt{W_c}\,(\bar t-\bar\mu),\quad D_*=\sqrt{W_c}\,\bar B.
$$

Compute numerical averages to give $x,D$. Given any trial vector $\gamma$ and residual $r_0=x-D\gamma$, a lower bound on $\min_{\|\beta\|\le R}\|x-D\beta\|$ is

$$
L=\max\left(0,\frac{r_0^\mathsf{T}x-R\|D^\mathsf{T}r_0\|}{\|r_0\|}\right).
$$

Use $L=0$ when $r_0=0$. Indeed $r_0^\mathsf{T}(x-D\beta)\ge r_0^\mathsf{T}x-R\|D^\mathsf{T}r_0\|$ for every admissible $\beta$. Cauchy–Schwarz gives the formula regardless of how $\gamma$ was chosen. When $\gamma$ is feasible, $U=\|r_0\|$ is an upper bound for this numerical cell minimum.

Let $\epsilon_{t,i},\epsilon_{\mu,i},\epsilon_{B,ik}$ bound the absolute cell-average errors in ring $i$, for basis column $k$. The triangle inequality and Frobenius norm give the uniform perturbation allowance

$$
\Delta=\sqrt{\sum_{ij}w_{ij}(\epsilon_{t,i}+\epsilon_{\mu,i})^2}
   +R\sqrt{\sum_{ij}w_{ij}\sum_k\epsilon_{B,ik}^2}.
$$

Then $[\max(0,L-\Delta),U+\Delta]$ encloses the optimum of the **exact cell averages**. Only the left endpoint supplies a bound on the continuous optimum. With any fixed $\beta$, fine-grid squared error of the exact cell averages cannot be below its coarse counterpart by subdivision, the nondecreasing density floors and nonnegative contributions of newly retained inner cells. This ordering also holds after taking the minimum.

## Cell means and analytic truncation bounds

Use a composite midpoint rule in each numerically averaged variable. For $k$ subintervals in $z$, a bound $C_z$ on absolute second derivative gives a mean error of $h^2 C_z/(24k^2)$. Add $b^2 C_\theta/(24k^2)$ if also averaging numerically in bearing. When averaging a pure angular harmonic of order $j$, instead use its centre value times $\operatorname{sinc}(jb/2)$, with $\operatorname{sinc}(x)=\sin(x)/x$ and value one at zero. Throughout, $r_+$ is the upper ring edge, $q=\sqrt{s^2+r^2}$ with source scale $s$, $u=s/q$, $v=r/(2\times6371.007180918)$ and $H_s=(r/q)\sqrt{1-v^2}$. On this annulus $v^2<0.42$. Primes denote derivatives in $z$.

**Truth.** Use 32 subintervals on both axes and the [pulse and log-sum derivative bounds](CONTINUUM.md#derivative-bounds-for-the-truth) with the actual WGS84 disk radius in the truth. Those bounds apply throughout this larger annulus.

**Mean before dilution.** With $\alpha=1/[\mathrm{reach}\,(1-e)]$, eccentricity $e$ and bearing $a$, use

$$
\log 100 +\log(1+\alpha q)-\log(1+\alpha s)-3\log(q/s)-\alpha(q-s)
+\alpha e\,A(r)\cos(\theta-a).
$$

Here $A=r\sqrt{1-v^2}$, multiplied by $1-u$ for tapered advection only. For normalized transport subtract the model's constant log amplification. Use 64 radial midpoints and exact angular averaging. Set

$$
C_z=3+2\alpha r_+ + 8\alpha e r_+.
$$

In fact $|(\log q)'|\le1$, $|(\log q)''|\le1/2$, $|q''|\le2r$, and the second derivative of $\log(1+\alpha q)$ has magnitude at most $1/2+1/4$. For $A_0=r\sqrt{1-v^2}$, $A_0'=r(1-2v^2)/\sqrt{1-v^2}$ has magnitude at most $r$, and $A_0''=A_0'-r v^2(3-2v^2)/(1-v^2)^{3/2}$ gives $|A_0''|\le4r$. Since $|u'|\le1$ and $|u''|\le2$, the tapered product has $|A''|\le8r$.

**Dilution.** Include every term of the [amended dilution table](CONTINUUM.md#what-remains-of-each-transported-mean). The cubic is common to all three blocks. Use 12 subintervals on each axis, with $(C_z,C_\theta)=(500,147)$ per active term, adding the errors. The angular bound is unchanged. For the wider radial domain, $J=(\log H_s)'=u^2-v^2/(1-v^2)$ still has $|J|\le (1-H_s^2)/0.58$ and $|J'|\le2u^2+2v^2/0.58^2$. From $d_0=1-H_s\cos(\theta-a)$ and the [same derivative argument](CONTINUUM.md#derivative-bounds-for-dilution),

$$
|(\log d_0)'|\le 2/0.58<3.5,\qquad
|(\log d_0)''|\le 2/0.58^2+4+4/0.58^2+(2/0.58)^2<36.
$$

Thus $3[2+3\cdot36+(2+3\cdot3.5)^2/4]<500$ bounds the absolute second derivative of each term.

**Coupled basis.** Keep the intercept exact. Use 512 radial midpoints and exact angular averaging for all other columns. For a radial band length $\ell$ write $f=r^2/(r^2+\ell^2)$, so the first and second log derivatives of $f$ have magnitudes at most 2 and 1. Those of $H_s$ have magnitudes at most 1 and $0.5+2\cdot0.42/0.58^2<3.1$. With angular power $p_0$ and spectral amplitudes $a_j$, the variance-matching factor $N$ satisfies

$$
N^2 = \frac{1+\sum_{j=1}^3 H_s^{2j}/j^{2p_0}}{\sum_{j=0}^8 a_j^2 H_s^{2j}}.
$$

Each polynomial's nonnegative terms normalized by their sum give a distribution on $j$. The first log derivative of $N$ is the difference between the two mean orders times $J$. Its second is that difference times $J'$ plus twice the difference between the two order variances times $J^2$. Mean differences have magnitude at most 8 and variances lie in $[0,16]$, so $|(\log N)'|\le8$ and $|(\log N)''|\le8\cdot3.1+32<57$.

Each radial multiplier $g=(2/\sqrt3) f N a_j H_s^j$ is below 1.8 because $N^2 a_j^2 H_s^{2j}$ does not exceed the numerator in $N^2$, which is at most $1+1+1/4+1/9$. Its first and second log derivatives have magnitudes at most $18$ and $83$. Use $|g''|\le1.8(18^2+83)<750$. For the extra local harmonics, $j=1,2,3$, the radial part is a difference of terms $(H_s\ell/\sqrt{r^2+\ell^2})^j$ with $s=3$ and the actual source scale, multiplied by support in $[0,1]$ and divided by $j$. Each product has magnitude at most one and log derivatives bounded by $2j$ and $3.6j$. Use $C_z=64$ for these columns since $2(4j^2+3.6j)/j<64$.

## Computation and diagnostics

Compute $H=D^\mathsf{T}D$, $c=D^\mathsf{T}x$ and $\nu=x^\mathsf{T}x$ by grouping common angular harmonics, radial coefficients and dilution terms. In these coordinates use

$$
r_0^\mathsf{T}x=\nu-\gamma^\mathsf{T}c,\quad
D^\mathsf{T}r_0=c-H\gamma,\quad
\|r_0\|^2=\nu-2\gamma^\mathsf{T}c+\gamma^\mathsf{T}H\gamma .
$$

Use the symmetrized Gram matrix to propose $\gamma$. Record its extreme eigenvalues. For the proposal only, replace small negative eigenvalues by zero. For $\lambda>0$, solve in this eigenbasis with denominators $d_j+\lambda$ for eigenvalues $d_j$. Take 70 bisections starting from $[0,\max(1,2\|c\|/R)]$ to locate the smallest tested positive multiplier giving norm at most $R$. Rescale if necessary to remain inside $R(1-10^{-12})$. Evaluate both bounds using the original unmodified inner products. The witness does not require convergence or invertibility of $H$.

* Retain both grids, every shape's two endpoints, all error allowances or enough information to reconstruct them, the largest numerical $U-L$ by design, and the principal witnesses. Re-rank in registered scale, power and mean-index order. For each layout, field and mode give each grid's minimum lower endpoint. For a combined bound first take the larger lower endpoint for each fixed candidate, then minimize over candidates. Never use an upper endpoint to bound the continuum from above.
* As a manufactured control use uniform normalized weight on $z,\theta\in[0,2\pi]$, $f=2\sin(z)\cos\theta$, basis $[1,f,2\sin(z)\sin\theta,0]$, ball radius $3/4$, and log targets $2f$ and $f/2$ with zero mean offset. The exact continuous minima are $5/4$ and zero by orthonormality of the three nonzero columns. On an $8\times32$ grid the first exact cell minimum is $(5/4)\operatorname{sinc}(h/2)\operatorname{sinc}(b/2)$, and the second remains zero. Check the exact formula within $10^{-7}$ and require midpoint enclosures to contain both cell minima within $10^{-7}$.
* On independent rings at 8, 30, 300, 900, 4096 and 8192 km with 48 bearings, require agreement with the transported means of every scale, shape and continuation to $10^{-8}$ absolute and with both wrapped bases and the analytic truth to $10^{-10}$. Check the joint angular and radial averaging and compressed inner products against explicit small dense examples with and without a taper. For each of the 72 grid minima of the lower endpoint, also compute the two witness values from explicit weighted rows and the selected coefficients, without normal equations. Require agreement within $10^{-7}$ RMS.
* Require positive density floors below all evaluated truth midpoint densities to $10^{-10}$ relative, monotonicity on subdivision within $10^{-10}$ relative and total floor mass no larger than the retained annulus volume fraction to $10^{-10}$ absolute. Require all outputs finite, no eigenvalue below $-10^{-10}\max(1,\lambda_{\max}(H))$, and proposed coefficient norms at most $R$. A negative residual square below $-10^{-12}$ is a failure. Clip smaller negative roundoff to zero and record the count. Require both $L\le U$ and coarse lower at most fine upper within $10^{-7}$, and $U-L\le10^{-6}$ RMS before quadrature allowances, for every candidate.
* Keep all failed diagnostics, withhold affected claims and report any vacuous lower endpoints. A positive endpoint concerns only the named synthetic log field, continuous truth weighting, layout and coefficient ball. The derivation bounds truncation and permits any feasible witness in real arithmetic. Binary arithmetic in the analytic functions, inner products and witnesses is not enclosed by directed rounding.
