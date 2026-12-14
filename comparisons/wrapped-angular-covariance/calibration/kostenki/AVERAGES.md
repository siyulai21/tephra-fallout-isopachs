# What can averaging change when the sections share a field?

[Study plan](PLAN.md) · [Historical conditional model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/4fcad0315a1d591d52abdaba7d6ad77aa357c3fe/src/empirical_isopach/models/wrapped_angular/regional.py#L156-L199)

The excavation report gives a mean. A predictive interval for a single bed does not automatically describe that mean. Here is a bound that needs neither a section count nor independent section residuals. Its central assumption is that **every section has the same co-located conditional law**. It does not cover systematically different sections, selective logging or a maximum.

## Which uncertainty is shared?

Select one posterior component $g$ with its published weight $w_g$ and retain it for every section. A component includes its completed training reports. At one specified test location the natural log of a bed thickness in cm has law

$$
Y_j=C+\epsilon_j,\qquad
C\mid g\sim N(m_g,s_g^2),\qquad
\epsilon_j\mid C,g\sim N(0,\nu_g^2).
$$

$C$ includes both the regional log field **and** the local spatially correlated effect. Each residual has the same conditional distribution given $C,g$. Their dependence may vary with $C,g$. This allows much more dependence than the model's independent observation noise. It is a sensitivity analysis.

To obtain these parameters let $B$ be the training basis matrix, $b$ the test basis column, $R$ the local correlation matrix, $r$ the corresponding test cross-correlations, $\sigma$ the total bed log standard deviation and $f$ the spatially correlated fraction. Suppress $g$ in the formulas. Write $e_i$ for each training row's reported log error and $y-\mu$ for completed log readings minus transported means. The historical model uses

$$
\begin{aligned}
\nu^2&=(1-f)\sigma^2,\\
K&=BB^\mathsf{T}+f\sigma^2 R+
  \operatorname{diag}(\nu^2+e_i^2+10^{-9}),\\
h&=Bb+f\sigma^2 r,\\
m&=\mu_*+h^\mathsf{T}K^{-1}(y-\mu),\\
s^2&=b^\mathsf{T}b+f\sigma^2-h^\mathsf{T}K^{-1}h.
\end{aligned}
$$

The test row has zero extra log error. There is no training jitter in the test variance. The model's bed variance is $s^2+\nu^2$. Even when $f=0$, the sections share the regional uncertainty. The common Gaussian variance is strictly positive. Conditioning additionally on the nonintercept coefficients and the whole local process leaves an intercept with prior variance 16, observed with independent noise variances at least $\nu^2>0$. Hence $s^2\ge(1/16+n/\nu^2)^{-1}$ for $n$ training readings.

## Extremes for a weighted arithmetic mean

Take any finite number of sections and nonnegative fixed weights $a_j$ summing to one. The arithmetic mean in thickness units is $A=\sum_j a_j e^{Y_j}$. For each threshold $t>0$ we seek a lower bound on $\Pr(A>t)$ and an upper bound on $\Pr(A\ge t)$. This distinction protects against ties under unusual dependence.

Given $C,g$, write $X_j=e^{\epsilon_j}$, $d=t e^{-C}$ and $M=E[X_j]=e^{\nu^2/2}$. Let $X$ have this common law. Applying Jensen's inequality to a positive part yields, for $k<d<l$,

$$
\Pr(A\ge t\mid C,g)\le
\frac{E[(X-k)_+]}{d-k},\qquad
\Pr(A>t\mid C,g)\ge
1-\frac{E[(l-X)_+]}{l-d}.
$$

Use the nontrivial upper bound for $d>M$ and the nontrivial lower bound for $d<M$. For $Z\sim N(0,1)$, the log conditional means above or below a normal cut $z$ are

$$
h_+(z)=\nu^2/2+\log\Phi(\nu-z)-\log\Phi(-z),\qquad
h_-(z)=\nu^2/2+\log\Phi(z-\nu)-\log\Phi(z).
$$

These follow by completing the square in $E[e^{\nu Z}]$ on each tail. Each is strictly increasing by conditioning on an ordered interval. Their ranges are $(\log M,\infty)$ and $(-\infty,\log M)$ respectively.

For $d>M$, choose $z$ with $h_+(z)=\log d$ and $k=e^{\nu z}<d$. Then $E[(X-k)_+]=(d-k)\Pr(Z>z)$. The upper bound is $\Pr(h_+(Z)>\log d)$, which is one when $d\le M$. For $d<M$ choose $h_-(z)=\log d$ and $l=e^{\nu z}>d$. The second quotient equals $\Pr(Z\le z)$. The lower bound becomes $\Pr(h_-(Z)>\log d)$, zero when $d\ge M$. These cuts minimize the positive-part ratios. Differentiating the upper ratio gives the sign of $E[X\mid X>k]-d$ and differentiating the lower-tail ratio gives the sign of $E[X\mid X<l]-d$.

Integrating first over the shared Gaussian $C$ gives a one-dimensional calculation for each component and sign. Here the auxiliary $Z$ is independent of $C,g$ and each $h$ uses that component's $\nu_g$.

$$
J_\pm(t)=\sum_g w_g E_Z
\Phi\left(\frac{m_g+h_\pm(Z)-\log t}{s_g}\right).
$$

Consequently

$$
J_-(t)\le \Pr(A>t)\le\Pr(A\ge t)\le J_+(t).
$$

### Why no uniformly sharper bound is available under these assumptions

At a fixed $d>M$ let $q$ be the upper tail probability just found. Split the residual distribution at the upper tail of probability $(1-\eta)q$ for $0<\eta<1$. Select that tail or its complement by **one common random indicator** with the corresponding probabilities. Within the selected part draw sections independently and give them equal weights. Every individual residual retains its required conditional Gaussian law. In the upper tail the conditional arithmetic mean is strictly greater than $d$, so by the law of large numbers the limiting probability of exceeding $d$ is at least $(1-\eta)q$. For $d<M$ ordinary independent sections give limiting probability one.

For the lower extreme reverse the construction. At $d<M$ isolate a lower tail of probability $(1-\eta)\Pr(Z\le z)$ with $h_-(z)=\log d$. The conditional arithmetic mean within that tail is below $d$. For $d>M$ ordinary independent sections give limiting exceedance zero. The equality $d=M$ has probability zero since $s>0$. All cut choices are measurable by the continuous inverse formulas. Let a common section count grow and then send $\eta$ to zero. Bounded convergence gives the stated upper and lower extremes for the mixture. Each finite construction gives zero ties by continuity within each selected part.

These are suprema and infima in the closure over counts and conditional dependence. This construction permits dependence to vary with the shared field and the threshold being studied. It supplies no claim that a finite excavation or one fixed law attains all extremes together.

Other couplings really can make ties. Given $C,g$, take two equally weighted section residual thicknesses with common density $p$ on $(0,\infty)$ and extend $p$ by zero to negative arguments. Set $q(x)=\min(p(x),p(2d-x))$ and $a=\int q(x)\,dx$. With probability $a$ draw $X$ from $q/a$ and set the second thickness to $2d-X$. Otherwise give both the same draw from $(p-q)/(1-a)$. Symmetry about $d$ preserves both marginal densities. For lognormal $p$, $0<a<1$, so the resulting arithmetic mean of bed thicknesses in cm equals $t$ with positive probability even after integrating over $C$.

## Benchmarks for interpretation

The one-section probability of exceeding $t$ and the limit for equal weights on conditionally independent sections are, respectively,

$$
P_1=\sum_g w_g\Phi\left(\frac{m_g-\log t}{\sqrt{s_g^2+\nu_g^2}}\right),\qquad
P_\infty=\sum_g w_g\Phi\left(\frac{m_g+\nu_g^2/2-\log t}{s_g}\right).
$$

$P_\infty$ retains the common uncertainty even when the residual mean converges. Neither expression alone bounds all finite counts. For a looser comparison put $D_g=\exp(m_g+(s_g^2+\nu_g^2)/2-\log t)$ and $z_g=(m_g+\nu_g^2/2-\log t)/s_g$. One Markov bound is $\min(1,\sum_g w_gD_g)$. Conditioning on $g$ before applying Markov gives $\sum_g w_g\min(1,D_g)$. Conditioning additionally on $C$ gives the still smaller or equal bound

$$
\sum_g w_g\left[\Phi(z_g)+D_g\Phi(-z_g-s_g)\right].
$$

The latter integrates $\min(1,M e^C/t)$ by completing the square below $C=\log t-\log M$. Jensen's upper bound cannot exceed it since $k=0$ is available in the positive-part inequality.

For numerical bounds transform to $u=\Phi(Z)$. Both integrands increase over $0<u<1$. Their limits at 0 and 1 use $h_+(-\infty)=h_-(+\infty)=\nu^2/2$, $h_+(+\infty)=+\infty$ and $h_-(-\infty)=-\infty$. Left and right sums on $N$ equal cells therefore enclose each integral in real arithmetic. Their widths are exactly $(1-P_\infty)/N$ for $J_+$ and $P_\infty/N$ for $J_-$. This eliminates truncation of rare normal tails. Ordinary floating-point evaluation still requires checks.
