# Bounds on large-volume probabilities before screening

[Whole-disk expectation protocol](../enco-envelope/design.md) · [Continuous-sector probability calculation](../continuous-volume/README.md) · [Pirehueico interval analysis](../enco-tilt/pirehueico.md)

An immense expectation need not imply an appreciable probability at a specified threshold. Conversely, a small Earth-volume probability may still leave important uncertainty at geologically relevant scales. Having seen the Enco disk ceilings and the Pirehueico failure, test whether the shape-specific mixture and higher moments separate the revised transport laws. These cases are development evidence. The thresholds diagnose model behaviour and do not set a geological upper limit.

## Fixed comparisons

- Use the [disk protocol's](../enco-envelope/design.md) complete priors, archived observations, event handling and all 225,792 components at Enco and Pirehueico. Include 100, 10,000 and 1,000,000 km³ and the volume of the Earth-area sphere. Test the probability that the physical integral strictly exceeds each level. Use full-model bounds throughout.
- For both revised means compute upper bounds on the same 32- and 64-bearing complete disk partitions. Use moment orders $1,1.5,2,3,4,6,8$. Report the global first-moment bound, the first-moment bound allowing clipping per component, each individual order and the minimum taken separately per component. Keep inconclusive results, including at 100 km³.
- For the original and both revised means compute lower bounds from the existing [24 bearing-aligned sectors](../../../benchmarks/wrapped_angular/sector_probability.py), with 4,096 radial subdivisions each. Add eight sectors using the radii 12–60 and 20–100 km with half-angles 9°, 15°, 45° and 75°. Report the original list separately. Maximize over sectors for each component and threshold. Do not add sector probabilities, including those from disjoint areas.
- Check the global first-moment result against the independent disk calculation, and the Enco lower bounds for the original sectors at the three largest thresholds against the [published calculation](../continuous-volume/full.csv). Check that lower bounds never exceed upper bounds, that increasing thresholds cannot increase an individual family of bounds, and that subdivision does not increase the moment upper bounds beyond numerical tolerance. Investigate any crossing, unexpected ordering or failed check before interpreting the result.
- Report evidence that an exceedance is less probable for one model than another only when the first upper bound lies below the second lower bound at the same threshold. Otherwise leave the ordering open. A one-sided bound by itself does not estimate the probability. No fitted packet, validation split, interval or weighting rule changes in this experiment.

## Upper bound for each component

Condition on measured point logs $y$ and a shape and covariance. Let $A$ denote the event that all interval readings lie inside their reported rectangle. With no intervals this event is certain. Write $D_j$ for the area of cell $j$ in km² times $10^{-5}$, $X$ for the physical log thickness in cm, and $V$ for the entire volume. For $p\ge1$, Minkowski's integral inequality implies

$$
\left(E[V^p\mathbf1_A\mid y]\right)^{1/p}
\le \sum_j D_j\sup_{x\in j}\left(E[\exp(pX(x))\mathbf1_A\mid y]\right)^{1/p}.
$$

This inequality requires no independence across locations. In particular the same latent field and interval event enter all cells. The [disk calculation](../enco-envelope/design.md#integrating-the-event-rectangle) applies pointwise after multiplying the deterministic log mean and each coefficient basis row by $p$. Let $K$ be the cell log-transport ceiling, $c\pm d$ the basis enclosure, $m$ the coefficient mean conditional at the interval midpoint and $C$ its covariance conditional on the precise interval readings. Define

$$
\ell=K+c^\top m+d^\top|m|,\qquad
s^2=c^\top Cc+2d^\top|Cc|+\lVert d\rVert^2.
$$

Use the half widths $h$, sensitivity matrix $B$ (called $A$ in the disk derivation), event probability ceiling $U$, midpoint log mass $F$ and log-density gradient $a_0$ from that calculation. Set $v=h\odot(|Bc|+|B|d)$ and $a=h\odot|a_0|$. The logarithm of the $j$th summand is bounded above by

$$
\log D_j+\ell+\tfrac12p\,s^2+
\min\left\{\frac{\log U}{p}+\sum_k v_k,\
\frac{F+\lVert a\rVert^2/6}{p}+\frac{a^\top v}{3}+\frac{p\lVert v\rVert^2}{6}\right\}.
$$

The minimum term is zero without events. Sum these upper bounds after exponentiating in log space, and call the result $R_p$. Apply Markov's inequality to obtain

$$
\Pr(V>t,A\mid y)\le\min\left\{U,\min_p (R_p/t)^p\right\}.
$$

Multiply by each prior times point likelihood, sum, divide by the total event evidence lower bound and cap at one. A different order may minimize each component and threshold. Also report the single-order results with and without componentwise probability clipping, retaining the unclipped global first-moment comparison.

## Lower bound including intervals

Use the existing Jensen inequality in geographic area with lower log-transport mean $M_0$, area factor $D$ and **area-averaged** basis $w\in c\pm d$. Conditional on event readings anywhere in the rectangle, the average field is Gaussian. Its mean plus $\log(D/t)$ has lower bound

$$
b=M_0+\log(D/t)+c^\top m-d^\top|m|-\sum_k v_k .
$$

Its standard deviation lies between $\max(0,\sqrt{c^\top Cc}-\lVert d\rVert)$ and $\sqrt{c^\top Cc}+\lVert d\rVert$ by $0\preceq C\preceq I$. Use the smallest compatible Gaussian upper-tail probability, with the lower deviation for negative $b$ and upper deviation for nonnegative $b$. At zero deviation the strict-exceedance indicator applies. The resulting lower bound holds for every event reading. Take the maximum across sectors before multiplying by the component's event probability lower bound. Sum with prior times point likelihood, and divide by the upper bound on total event evidence.

## Held-out analytic control

Use a synthetic isotropic transported mean with core $s=12$ km, reach 300 km, eccentricity zero, a single shared log-amplitude coefficient and no spatial residual. This case did not enter the development fits. Both revised laws have the same attenuation at zero eccentricity. Put $\alpha=1/300$ per km, disk radius $R$ and $q=\sqrt{s^2+R^2}$. Integrating the unperturbed 100 cm kernel in polar area gives exactly

$$
V_0=10^{-5}\frac{200\pi s^2}{1+\alpha s}\left(1-\frac{s}{q}\exp[-\alpha(q-s)]\right).
$$

This follows by integrating the negative derivative of $\exp[-\alpha(u-s)]/u$ from $s$ to $q$. Fix $Z,W$ independent standard normals. Let the amplitude log be $\log(100/V_0)+0.6Z+0.8W$. Test the unconditional distribution and the event $-0.4\le Z\le0.7$. Then $\log(V/100)$ is exactly standard normal in the first case. In the second, use positive one-dimensional quadrature over $Z$ and the exact conditional Gaussian tail. Check the sector and whole-disk bounds against these controls, and verify conditional moments against the closed Gaussian exponential tilt. Include all four primary thresholds plus 20 and 300 km³ near the centre. Retain log probabilities in the tails. Tests can use synthetic mixed weights to separate clipping after summation from clipping within components.

As in the preceding studies, the mathematical inequalities precede rounding. These comparisons check the numerical implementation against independent controls. They are not machine-certified interval arithmetic.
