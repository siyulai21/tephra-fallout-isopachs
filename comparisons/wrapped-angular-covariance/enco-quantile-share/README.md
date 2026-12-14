# How much of the expected deposit volume can sit above an upper percentile?

A reported mean and percentile can constrain each other. In some field
models an uncertain multiplier applies to the entire deposit, independently
of its remaining shape. Even if that shape is unknown, the multiplier
limits how much of the mean the largest outcomes can carry.

Consider a hypothetical 97.5th percentile of 10 km³. Suppose the model
retains an independent Gaussian standard deviation of at least 0.5 in
**natural log volume**. The following tests use only those two statements
and the proposed mean. They describe a distribution of reconstructed
volumes conditional on a survey. The percentages have no eruption-frequency
interpretation.

| Proposed mean | Implication for the largest 2.5% of outcomes |
| --- | --- |
| 10 km³ | They contribute more than 60.5% of the mean. |
| 0.55 km³ | They contribute more than 70% and less than 95%. An 80% share is feasible. |
| 0.50 km³ | Incompatible with the two assumptions. Check whether the summaries and multiplier refer to the same distribution. |

These are manufactured examples. This analytical follow-up to
[the volume comparison](../enco-concentration/design.md) and
[its amplitude reduction](../enco-amplitude/design.md) uses no new field
calculations. The [rational check](../../../benchmarks/wrapped_angular/enco_quantile_share.py)
reproduces the inequalities using only Python's standard library.

~~~sh
python -IS benchmarks/wrapped_angular/enco_quantile_share.py
~~~

## When the check applies

Let $V$ be a positive-mean volume with finite expectation. For a known
$s>0$, assume
$$
V=Y\exp(sZ-s^2/2), \qquad Z\sim N(0,1),\qquad Y\ge0,\qquad Z\perp Y .
$$
The exponential factor has mean one. The remaining multiplier $Y$ may be
arbitrary, including a mixture across component labels. If each component
has its own independent scale $s_i\ge s$, allocate variance $s^2$ to
one new standard Gaussian shared in distribution across all labels.
The independent remainder of variance $s_i^2-s^2$ enters $Y$ as another
mean-one lognormal multiplier. A lower bound $s$ therefore suffices.

For a regional deposit built by integrating the exponential of a Gaussian
log-thickness field, a spatially constant log-amplitude can supply this
factor. For example, within one Gaussian posterior component with
positive-definite coefficient covariance $C$, let the first coefficient
have loading four everywhere. Conditional on the other coefficients
its residual log-amplitude has standard deviation
$4/\sqrt{(C^{-1})_{00}}$. Its conditional mean can depend on those other
coefficients. The residual is independent. Use a lower bound across all
positive-weight components. A prior scale, a marginal log-thickness
standard deviation, the spread of independent station errors or the
integral of a pointwise percentile map cannot establish this premise.

Fix $0<\alpha<1$ and the positive quantile $q$ of order $1-\alpha$.
For $s>0$ positivity of $q$ requires $P(Y>0)>\alpha$. The positive part
of the volume distribution is then continuous with positive probability
on every positive open interval. Hence $P(V>q)=\alpha$. Define
$$
x=E[V]/q,\qquad R=E[V\,1_{\{V>q\}}]/E[V] .
$$
Both sides of $q$ carry positive expectation, so $0<R<1$.

## Sharp region

Use $\Phi,\phi$ for the standard normal CDF and density. For $0<p,r<1$
write
$$
\begin{aligned}
\eta(p)&=\exp\{s\Phi^{-1}(p)+s^2/2\},&
g(p)&=\Phi(\Phi^{-1}(p)+s),\\
b(p)&=\eta(p)(1-g(p)),&
\psi(r)&=\Phi(\Phi^{-1}(r)-s)\exp\{-s\Phi^{-1}(r)+s^2/2\}.
\end{aligned}
$$
Extend $b,\psi$ by zero at both ends, and set $\eta(0)=g(0)=0$.

**All feasible pairs** have $g(\alpha)\le R<1$. At $R=g(\alpha)$
the only possible ratio is $x=\eta(\alpha)$. At $g(\alpha)<R<1$ the
exact feasible interval is
$$
\boxed{\quad \frac{\alpha}{\psi(R)}\ \le\ x\
<\ \frac{b(\alpha)}{1-R}\quad } .
$$
If $Y$ must be positive almost surely, replace the lower inequality
by a strict one in this interval. The upper endpoint is a limit.
Sharpness here permits arbitrary residual distributions conditional
only on the displayed assumptions. An individual spatial model can
impose further restrictions.

For a reported $x$, check
$$
R\ge g(\alpha),\qquad R\ge 1-b(\alpha)/x,\qquad
\psi(R)\ge\alpha/x .
$$
Use the strictness rules above. The final test can exclude both low
and high shares. For an uncertain ratio in $[x_-,x_+]$ with
$0<x_-\le x_+<\infty$, conservative tests use $x_-$ in the second
inequality and $x_+$ in the third.

## Necessity

Put $p=P(V>q\mid Y)$. Conditional on $Y>0$ the threshold for $Z$ is
$-\Phi^{-1}(p)$, giving $Y/q=\eta(p)$. Completing the square in the
normal density shifts the volume-weighted tail probability to $g(p)$.
The equalities also hold at $Y=0$. Thus
$$
E[p]=\alpha,\qquad E[\eta(p)]=x,\qquad
E[\eta(p)g(p)]=xR,\qquad E[b(p)]=x(1-R).
$$

For finite $t$, the normal tail ratio
$$
D(t)=\Phi(-t)/\phi(t)=\int_0^\infty \exp(-tu-u^2/2)\,du
$$
is positive and strictly decreasing. Differentiation yields
$$
b'(p)=sD(\Phi^{-1}(p)+s)-1,\qquad
\psi'(r)=1-sD(s-\Phi^{-1}(r)).
$$
Both derivatives strictly decrease. The claimed endpoint extensions
follow by Gaussian tail decay, using $D(t)\le1/t$ for $t>0$ in the
products that otherwise have indeterminate limits. Hence $b$ and
$\psi$ are strictly concave. Jensen's inequality gives
$x(1-R)\le b(\alpha)$, with equality only for constant $p$.

Now weight each residual outcome in proportion to $Y$, meaning that
$dP^*/dP=Y/E[Y]=\eta(p)/x$. Under this probability,
$$
E^*[g(p)]=R,\qquad E^*[\psi(g(p))]=\alpha/x ,
$$
since $\psi(g(p))=p/\eta(p)$ on $Y>0$ and points with $Y=0$ have
zero weight. Jensen gives $\alpha/x\le\psi(R)$, with equality only
when $p$ is constant on $Y>0$.

Combining these inequalities gives
$$
\frac{1-R}{\psi(R)}\le\frac{b(\alpha)}{\alpha}
=\frac{1-g(\alpha)}{\psi(g(\alpha))}.
$$
The left-hand function of $R$ strictly decreases. Its derivative is
$-[\psi(R)+(1-R)\psi'(R)]/\psi(R)^2<0$ because the tangent to the
strictly concave $\psi$ lies above $\psi(1)=0$ at 1. This proves
$R\ge g(\alpha)$. Equality forces equality in both applications of
Jensen and is attained by setting $Y=q\eta(\alpha)$.

**A consistency check without knowing $R$.** The derivative $\psi'$
decreases from 1 to $-\infty$, with unique zero $r_*$. Set
$r_0=\max\{g(\alpha),r_*\}$. The smallest possible ratio in the class
allowing $Y=0$ is $\alpha/\psi(r_0)$ by the constructions below. It
is an infimum for strictly positive $Y$, attained only if
$r_0=g(\alpha)$. This test becomes stricter as the assumed independent
scale increases. At each fixed $r$ and $z=\Phi^{-1}(r)$,
$\psi(r)=\phi(z)D(s-z)$ strictly decreases with $s$, and the permitted
range $r\ge g(\alpha)$ shrinks.

## Attainment and limits

Fix $R>g(\alpha)$ below one. Construct a random $p$ on $[0,1)$
independently of $Z$ and take $Y=q\eta(p)$. Two linear restrictions suffice,
$$
E[p]=\alpha,\qquad E[\eta(p)(g(p)-R)]=0 .
$$
Every construction below has positive finite mean and positive $q$
as the unique percentile.

* **Lower endpoint.** Write $p_*=\Phi(\Phi^{-1}(R)-s)>\alpha$.
  Use $p=p_*$ with probability $\alpha/p_*$ and zero otherwise.
  This attains $x=\alpha/\psi(R)$. If $Y$ must be positive, equality
  would force $p$ constant everywhere. To approach the endpoint in
  that case, take $p=\epsilon$ or $t$, with
  $0<\epsilon<\alpha$ and probability
  $(\alpha-\epsilon)/(t-\epsilon)$ at $t$. At $t=p_*$ the second
  restriction's left side is negative. At any fixed $t_1\in(p_*,1)$
  it is positive for sufficiently small $\epsilon$. Continuity gives a
  root between the two. As $\epsilon\downarrow0$, every limiting root
  in $[p_*,t_1]$ has $g(t)=R$ and thus equals $p_*$.
* **Upper endpoint.** Take $\beta>p_*$ tending to one. Assign $p=\beta$
  with probability $e$ and $p=p_0=(\alpha-e\beta)/(1-e)$ otherwise.
  For $e=0$ the second restriction gives a negative value, for
  $e=\alpha/\beta$ a positive one. A root is strictly between them,
  so both support points are positive. At that root,
  $$e\,\eta(\beta)[g(\beta)-R]
  =(1-e)\eta(p_0)[R-g(p_0)]\le R\eta(\alpha).$$
  The coefficient of $e$ on the left diverges, forcing $e\to0$ and
  $p_0\to\alpha$. Therefore $E[b(p)]\to b(\alpha)$, giving
  $x\to b(\alpha)/(1-R)$. Attainment would contradict strict Jensen.
* **Interior.** The lower and upper limits are strictly ordered since
  $(1-R)/\psi(R)$ strictly decreases. Mix one construction below and
  one above any proposed interior $x$ to achieve it exactly. Both
  restrictions and $E[\eta(p)]$ are linear in that mixing probability.
  Even with $Y>0$ this works by choosing sufficiently close approximations.

## Edge cases

At $s=0$ allow arbitrary $V=Y$ and use the lower generalized inverse
for $q>0$. Include an independent random fraction of any ties at $q$
to select exactly probability $\alpha$ for $R$. The conditions become
$$
Rx\ge\alpha,\qquad 0<(1-R)x\le1-\alpha .
$$
Indeed the selected volumes are at least $q$ and the rest at most $q$.
The body has strictly positive expectation since the CDF at $q/2$ is
less than $1-\alpha$. Conversely put $A=Rx$, $B=(1-R)x$ and assign
probabilities $1-\alpha-B,B,\alpha$ to $V/q=0,1,A/\alpha$. If zero
is excluded, use a sufficiently small $\epsilon>0$ in its place, with
mass $(1-\alpha-B)/(1-\epsilon)$ and the balance of the body at one.
If strict exceedance must have probability $\alpha$, require $A>\alpha$.
For fixed interior $r,p$, as $s\downarrow0$ the functions
$g(p),b(p),\psi(r)$ tend to $p,1-p,r$. Endpoint attainability changes
because ties are possible in the zero-scale law.

For fixed $s>0$ and a fixed positive-mean law as $\alpha\downarrow0$,
$q\to\infty$ and $x\to0$. Finite expectation gives $R\to0$ by dominated
convergence, even though $R$ may be much larger than $\alpha$.
A missing mean, a zero mean or a zero percentile invalidates the ratio
check.

### A numerical trap near the lower endpoint

The first [floating-point construction test](../../../tests/test_enco_quantile_share.py)
tried $p_0=10^{-12}$ for the low branch of the 80% example. It failed
to bracket that share with the second probability capped at 0.95.
The small probability corresponds to $\eta(p_0)>0.03$, large enough
to affect a proposed ratio of 0.055. The test retains this failure and
instead decreases the low **conditional mean** relative to $q$, first
to $10^{-6}$ and then $10^{-12}$. In the latter check its event
probability is below $\phi(55)/55$ and rounds to zero, while the
expectation contribution remains positive. These limiting checks use
ordinary numerical arithmetic. The proof of attainability is separate.

## How to verify the examples

At $s=0.5,\ \alpha=0.025$, direct bounds give
$0.394<b(\alpha)<0.395$. Thus $x=1$ implies $R>0.605$.
At $x=0.055$ we require $\psi(R)\ge5/11$. The values at 0.70 and
0.95 are both below that threshold and the value at 0.80 is above.
Strict concavity therefore forces $0.70<R<0.95$.
The value 0.80 also passes the body inequality strictly and exceeds
$g(\alpha)$, so the construction applies. Finally a tangent at
$r_0=\Phi(1)$ has positive slope and value below 0.48 when extended
to 1. Thus $\psi(R)<0.48$ throughout, excluding $x=0.05$, which
requires at least 0.5.

The checker encloses these particular CDF and exponential values by
rational Taylor sums, bounding $\pi$ from the arctangent identity
$\pi/4=4\arctan(1/5)-\arctan(1/239)$. It checks the small-scale,
zero residual and remote-tail examples as well. The arithmetic applies
only to the manufactured inputs. A real comparison would separately
need uncertainty bounds for its mean, quantile and surviving amplitude.
