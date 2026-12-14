# Covering an uncertain test location in a fixed posterior

[Scope of the Borshchevo comparison](PLAN.md) · [Historical projection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/core/earth.py#L15-L56) · [Forecast equations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/regional.py#L156-L201)

These analytical inequalities apply to a **fixed** regional posterior with its current positive Gaussian mixture weights, conditional means and covariances. They concern a new reading location. They do not cover changing a training site, relocating the vent, moving the training mask, a different preservation model, numerical screening errors or the physical cause of a discrepancy. Calculated limits use ordinary floating point.

## From a geodesic disk to chart coordinates

Let $A$ be the axis factor in the historical ellipsoidal Lambert azimuthal equal-area chart. Use $u=(x/A,Ay)$ in kilometres. The chart under this scaling is the spherical Lambert projection of authalic coordinates. The WGS84 semimajor axis is $a$ and its eccentricity squared is $E<0.007$. Write $s=\sin\phi$ at geodetic latitude $\phi$, and define authalic latitude $\beta$ and radius $R$ by

$$
q(s)=2(1-E)\int_0^s(1-Ev^2)^{-2}\,dv,\qquad
\sin\beta=q(s)/q(1),\qquad R=a\sqrt{q(1)/2}.
$$

The derivative of $\sin\beta$ with respect to $s$ lies between $(1-E)^2$ and $(1-E)^{-2}$. This follows by bounding the integrand between its endpoint values, both in $q'$ and in $q(1)$. The same bounds hold for $(1\pm\sin\beta)/(1\pm s)$ by integrating from the corresponding pole. Therefore $\cos\beta/\cos\phi$ obeys them as well.

The parallel scale of the ellipsoid-to-sphere map is $R\cos\beta/(N\cos\phi)$ with $N=a/\sqrt{1-E s^2}$. Since $1-E\le R/N\le(1-E)^{-1/2}$ and the meridian scale is its reciprocal **after including the cosine ratio** by equal area, the operator norm is at most $(1-E)^{-3}<1.022$. The mapped length of any 1 km geodesic is at most 1.022 km. This is a bound on path lengths, irrespective of the bearing or source-centred great-circle direction.

Require $R>6300$ km and initial scaled radius $r_0=\|u_0\|<2300$ km. The angular distance $c$ to the vent on the authalic sphere along any such path cannot exceed $2\arcsin(2300/(2R))+1.022/R<0.38$ radians. Since projected radius is $2R\sin(c/2)$, radial and tangential scales are $\cos(c/2)$ and $\sec(c/2)$. Hence the whole geodesic disk lies within

$$
\|u-u_0\|\le d=1.10\ {\rm km}.
$$

Here $1.022\sec(0.19)<1.10$. Use this larger chart disk throughout. These are properties of the mathematical projection. The numerical coordinate transform and the approximate reported position are separate issues.

## Changes in the regional basis

Use only the original [crosswind-polar effective mode and wrapped basis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/geometry.py). Require zero local directional support. Put $r_-=r_0-d$, $r_+=r_0+d$ and require $r_-$ positive and above the inner continuation, $r_+<D/\sqrt2$, where $D=2(6371.007180918)$ km is the **model** diameter. For each scale $s_0$ let

$$
q_r=\sqrt{r^2+s_0^2},\qquad
\rho=\sqrt{1-r^2/D^2},\qquad h=r\rho/q_r.
$$

The radial step $g_l=r^2/(r^2+l^2)$ has derivative $2g_l(1-g_l)/r\le1/(2r)$. On the disk $0<h\le1$, and

$$
\left|\frac{d\log h}{dr}\right|
=\frac{1}{r}\left|\frac{s_0^2}{q_r^2}-\frac{r^2}{D^2-r^2}\right|
\le\frac1r.
$$

Write the angular vector using real and imaginary parts of $v_j=a_j h^j\exp(\mathrm i j\theta)$ for $j=0,\ldots,8$, with $a_j$ the heat weights. The normalized feature is $n=v/\|v\|$ and its actual multiplier is $N=\sqrt{1+\sum_{j=1}^3 h^{2j}/j^{2p}}$ for $p=1$ or $2$. Require the spectral weighted mean of $j^2$ at $h=1$ to be below 2, for both $a_j^2$ and the corresponding finite reference spectrum. This is verified numerically for both powers. Tilting by $h^{2j}$ can only decrease a mean of $j^2$ since these weights are nonincreasing in $j$.

Along any unit speed path in the chart the radial and transverse velocities have squared sum one. Therefore $(\log h)'^2+(\theta')^2\le r^{-2}$, $\|v'\|/\|v\|\le\sqrt2/r$ and $\|n'\|\le\sqrt2/r$. The same spectral bound and Cauchy–Schwarz give $|(\log N)'|\le\sqrt2/r$. Since $n^\mathsf Tn'=0$, each of the seven radial bands in the wrapped basis has derivative norm at most $2\sqrt{(1/2+\sqrt2)^2+2}/r$. Here the scale multiplier is at most $2/\sqrt3$ and $N\le\sqrt3$. The intercept is constant. Integrating on the segment gives the uniform Euclidean bound on the probe vector $b$,

$$
\Delta_b=\frac{2\sqrt7\,d}{r_-}\sqrt{(1/2+\sqrt2)^2+2}.
$$

## Changes in the transported mean

Use $q_-=q_{r_-}$, $\rho_-=\rho(r_+)$, $J=r_+/(D^2\rho_-)$ and $F=(1+r_+J)d$. Any projection of $u\rho$ onto a fixed unit axis changes by at most $F$. The quantity $q_r$ changes by at most $d$. Let $c=s_0/q_r$, $c_+=s_0/q_-$ and $v=1-\mathrm{along}/q_r$ with $\mathrm{along}$ that signed projection. Bounds for the changes in $c$ and $v$ are $d_c=s_0 d/q_-^2$ and $d_v=(F+d)/q_-$. The latter uses $|\mathrm{along}|\le q_r$.

For reach $L$ and eccentricity $e$ put $\alpha=1/[L(1-e)]$, $\lambda=e/(1-e)$. The radial log factors and advection change together by at most $(3/q_-+\alpha)d+\alpha eF$. Indeed, $0\le\alpha/(1+\alpha q_r)\le1/q_r$ for the derivative of $\log(1+\alpha q_r)$. On $0\le c\le1$ and $0\le v\le2$,

* $c(1-c)(v/2)^3$ changes by at most $d_c+(3/2)c_+d_v$,
* $c(1-c)v$ changes by at most $2d_c+c_+d_v$,
* $(1-c)v$ changes by at most $2d_c+d_v$.

For each shape define $\Delta_\mu$ by adding $3\lambda[d_c+(3/2)c_+d_v]$ to the radial and advective bound for **all** dilution branches. Add $3\lambda(2d_c+c_+d_v)$ again on the finite branch or $3\lambda(2d_c+d_v)$ on the long branch. This uses the common cubic term, the opposing-direction variance in $[0,1]$ and $\log(1+x)$ being 1-Lipschitz on the nonnegative axis.

## Changes in mean and conditional standard deviation

For a fixed mixture term write $B$ for the training basis and $K$ for the reading covariance, including the local fraction $f$, total log noise scale $\sigma$, independent training error and the diagonal allowance $10^{-9}$. Use

$$
K=BB^\mathsf T+f\sigma^2H+E,\qquad E\succeq\nu^2 I,
\qquad \nu=\sigma\sqrt{1-f}.
$$

In this section $E$ denotes the independent covariance. $H$ is the unit local correlation on the training sites. Let $a=K^{-1}(y-\mu)$ for the complete readings of this component and $\widehat\beta=B^\mathsf Ta$. Write $\chi=1$ for a bed prediction and zero for the latent regional field. Use the original Borshchevo target's extra sensor variance, required to be zero.

The [local kernel](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/geometry.py) is $k(t)=(1+\sqrt3 t/l)\exp(-\sqrt3 t/l)$ on chord distances between $(u\rho,-r^2/D)$ in three dimensions. The differential of this lift has orthogonal radial and transverse images of lengths $1/\rho$ and $\rho$. Indeed the radial squared length is $(1-2r^2/D^2)^2/\rho^2+4r^2/D^2=1/\rho^2$. Thus each chord changes by at most $G=d/\rho_-$. Let $t_i$ be its nominal value to training row $i$. Bound each absolute change of the correlation vector by

$$
d_i = \max\{k((t_i-G)_+)-k(t_i),\ k(t_i)-k(t_i+G)\}.
$$

This uses monotonicity. The posterior mean at the probe is $\mu(u)+b(u)^\mathsf T\widehat\beta+\chi f\sigma^2 k(u)^\mathsf Ta$. An absolute change bound is

$$
\Delta_m=\Delta_\mu+\|\widehat\beta\|\Delta_b+\chi f\sigma^2\sum_i|a_i|d_i.
$$

For the conditional standard deviation $s(u)$ use the Gaussian prediction identity

$$
s(u)^2=\min_w\left\{\|b(u)-B^\mathsf T w\|^2+
f\sigma^2[\chi-2\chi w^\mathsf T k(u)+w^\mathsf T H w]+
\chi\nu^2+w^\mathsf T E w\right\}.
$$

The kernel bracket is nonnegative by positive semidefiniteness of the Matérn covariance on chord coordinates. The minimizer is $w=K^{-1}(Bb(u)+\chi f\sigma^2k(u))$. At that minimizer $\|w\|\le s(u)/\nu$ and $\|b(u)-B^\mathsf T w\|\le s(u)$. Evaluating the objective at the same $w$ after moving the site gives

$$
s(u')^2\le s(u)^2+2s(u)\left(\Delta_b+\chi f\sigma^2\|d_i\|_2/\nu\right)+\Delta_b^2.
$$

The correlation-change bound holds in either direction between the nominal location and any one candidate location. Reverse the argument to get

$$
|s(u')-s(u)|\le\Delta_s=\Delta_b+\chi f\sigma^2\|d_i\|_2/\nu.
$$

A second bound follows by taking both probes in the same Gaussian prior and coupling the same independent target nugget at them. This coupling preserves each marginal conditional law. The standard deviations are norms of the residuals after orthogonal projection off the same training span. The difference of the two norms cannot exceed the norm of the original difference. Therefore

$$
|s(u')-s(u)|\le\Delta_{s,2}=
\sqrt{\Delta_b^2+2\chi f\sigma^2[1-k(G)]}.
$$

Retain both bounds and use the smaller. For a bed $s\ge\nu$. For the regional field conditioning additionally on every coefficient except the shared log intercept gives $s\ge(1/16+n/\nu^2)^{-1/2}$ with $n$ training rows. Both are above the production arithmetic floor in this experiment.

## Probability envelopes

At every component let $m_-,m_+$ be the nominal mean minus and plus $\Delta_m$. Let $s_-$ be the greater of the applicable lower bound and the nominal standard deviation minus $\min(\Delta_s,\Delta_{s,2})$, and let $s_+$ be nominal plus that change limit. At log thickness $t$, the component CDF is at least $\Phi((t-m_+)/s)$ with $s=s_-$ for $t\le m_+$ and $s=s_+$ otherwise. It is at most $\Phi((t-m_-)/s)$ with $s=s_+$ for $t\le m_-$ and $s=s_-$ otherwise. The two endpoints increase continuously from zero to one. Sum with the fixed normalized packet weights.

The upper CDF's inverse bounds the quantile from below and the lower CDF's inverse bounds it from above. These bounds permit unrelated directions of change for different terms. They need not be sharp, especially if only one physical site can move for all components. They concern **marginal** distributions at each candidate location. They do not establish joint coverage of an entire spatial path.
