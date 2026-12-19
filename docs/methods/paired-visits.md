# Can visiting stations together change which survey is best?

**Yes, even when both stations have exactly the same chance of being visited under every schedule.** A positive report can tell us whether someone also searched the other site. That extra information need not benefit two proposed surveys equally.

This is an exploratory test with invented log thicknesses. The [earlier survey study](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/README.md) used independent visits. An independent critique proposed the two examples here after seeing those results. We knew the reversal before designing the additional comparisons. No measurements, costs or route assignments from an actual eruption enter this test.

[Short exercise](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/SHORT.md#test-what-a-second-visit-reveals) · [Calculation](../../benchmarks/paired_visits.py) · [Proof of the crossing](#why-there-is-just-one-crossing) · [Which schedules always improve separation?](visit-order.md) · [Checks](../../tests/test_paired_visits.py)

## The decision

Imagine choosing between two pairs of sites A and B. At each pair we want to distinguish two proposed fallout patterns. A potential log thickness has independent normal noise of unit standard deviation. We measure above a known cutoff of zero in these units. Each site has visit probability $1/2$. We know the two planned sites. Every detection from a visited site survives, but a non-detection and an unvisited site both leave a blank.

| Pair | True means | Competing means |
|---|---|---|
| A | $(0.5,-0.5)$ | $(2.5+h,-2.5+h)$ |
| B | $(0.5,-0.5)$ | $(-1.5+h,1.5+h)$ |

A common shift $h$ lets the competing pattern change its scale. Set one value for each comparison before seeing any observations. Choose the shift that minimizes the expected natural log likelihood ratio favoring the truth, the forward Kullback–Leibler divergence. A larger minimum means more expected evidence against even that rival. It gives no error probability for a realized survey.

Let $t$ be the probability of visiting **both** sites. The chance of visiting neither is also $t$. The chance of visiting just the first or just the second is $1/2-t$ each. These decisions are independent of the readings. Use the same schedule under both hypotheses.

| How the crew searches | $t$ | A (nats) | B (nats) | A minus B |
|---|---:|---:|---:|---:|
| Exactly one visit | 0 | 0.997647 | 0.694403 | +0.303244 |
| More often apart | 0.125 | 1.011219 | 0.727910 | +0.283309 |
| Independently | 0.25 | 1.030279 | 0.780041 | +0.250238 |
| More often together | 0.375 | 1.059294 | 0.886300 | +0.172993 |
| Both or neither | 0.5 | 1.181507 | 1.557121 | −0.375614 |

**The preference changes once** between $t=0.460068$ and $t=0.460069$. This narrow bracket refers to the specified numbers alone. For a mixture of independent visits and an all-or-none decision, $t=(1+w)/4$ with $w$ the fraction using the shared decision. The crossing occurs around $w=84\%$. The two schedules use one visit on average and can have different numbers of visits on an individual trip. Real travel costs can differ.

Both pairs gain information as visits change from independent to shared. B gains more. Under the all-or-none rule, finding ash at site 1 alone implies an unsuccessful search at site 2. That event has true probability 0.23906. At its best shift the rival for B assigns it just 0.00206. With independent visits, site 2 could simply have been skipped. A product of separate site likelihoods would give the same expected score under all five schedules and miss this change.

At $t=1/4$ the A minus B contrast in the *identities* of reporting sites is +0.21747 nats, and the contrast from measured depths given those identities is +0.03276. At $t=1/2$ they are −0.39572 and +0.02011. Each decomposition uses the shift minimizing the corresponding **total**. Holding $h=0$ also changes the answer. At independence the fixed contrast is −0.10167 nats and the adjusted contrast is +0.25024. Even at $t=0$ the fixed tie at one nat hides the difference after adjustment.

## What should the field record preserve?

* List the intended sites, the routes, actual searches including unsuccessful ones, the applicable threshold, which results were retained and which observations influenced later choices. Record whether a blank could be lost paperwork. Check whether the search process itself changed across crews, dates, surface types or inferred thickness.
* If only a list of detections survives, distinguish conditioning on those locations from modeling a verified frame. Knowing the frame and a marginal coverage fraction alone does not specify the joint distribution of the blanks.
* Seek an itinerary before extrapolating a comparison based on independent visits. A common policy about the chance of stopping is different from one decision to visit the entire route.

**A failure when crews react to previous results.** Take two independent readings with means 1 and 0. Toss a fair coin to visit the first site. If it is skipped, toss another fair coin for the second. Otherwise one crew visits the second site whenever the first reading exceeds 1. Another visits whenever it falls below 1. Both have the exact same visit probabilities, including $t=1/4$. Under the first rule the chance of two positive reports is $1/8$. Under the other it is $(\Phi(1)-1/2)/4$. On receiving both reports the first value is respectively above 1 or between 0 and 1. The two conditional laws are mutually singular. The boundary value 1 has probability zero. A joint distribution of visits independent of the readings cannot represent either policy. Introduce the actual decision process before treating the marks as independent truncated normals.

## Shared visit probabilities and shared visit events

The next comparisons relax the assumed search information. Truth still uses the stated visit schedule. The rival can optimize any free visit probability in $[0,1]$ together with $h$. As before, it must use the same choices across every possible outcome. Each experiment treats the search mechanism as specified on its own row.

| Information or freedom | A | B | Larger |
|---|---:|---:|:---:|
| Independent visits, one free rival visit probability | 1.020906 | 0.690477 | A |
| Independent visits, two free rival probabilities | 0.879439 | 0.413445 | A |
| All or none, one free rival route probability | 1.161756 | 1.540235 | B |
| Actual visits recorded, $t$ known | 1.304963 | 1.636103 | B |
| Condition on report list, one advance shift | 0.164852 | 0.357452 | B |

Recording visits makes a blank on a searched site a known limit. In expectation the complete record supplies half the sum of the two always-visited divergences at the chosen shift. The visit schedule contributes zero because it has the same distribution under both models. For the last row the expected conditional depth score weights each site by its chance of supplying a measurement. It too is invariant in $t$. The full hidden-visit likelihood lies between these two comparisons.

### When is the shift chosen?

For a **given** list, count one conditional likelihood per retained depth. A blank list gives zero. If we refit a separate shift for each possible list, a single positive site can always be matched. Only the two-site list contributes. With $p_i$ the true probabilities of readings above threshold and $T_i(h)$ the positive-depth divergences, the two calculations are

$$
\min_h\ \tfrac12\sum_i p_i T_i(h)
\quad\text{and}\quad
t p_1p_2\ \min_h\{T_1(h)+T_2(h)\}.
$$

In A the second expression is 0.05268 nats at independence and 0.10536 with shared visits. In B it is 0.07468 and 0.14935. The second expression vanishes at $t=0$. As a simple check, set both true means to zero and the two rival means to $(-1,1)$ before the shift. The ratio of the second to the first is exactly $t$. In A and B the two conditional fits require different shifts. In general, a common optimum would set both $T_1'+T_2'=0$ and $p_1T_1'+p_2T_2'=0$. When $p_1$ differs from $p_2$ this requires both sites to match at the same shift. When $p_1=p_2$ the two sums are proportional. Each positive-depth loss is strictly convex. This comparison of shifts presumes that both reports together are possible. Neither calculation fits a separate shift to every realized pair of measured depths.

## Reconstruct the calculation

Write $p_i=\Phi(m_i)$ and $q_i=\Phi(n_i+h)$ for the two detection probabilities before visiting. In order of reports at neither site, the first only, the second only and both, the observed probabilities are

$$
P=\big(1-(p_1+p_2)/2+t p_1p_2,\ p_1(1/2-tp_2),\ p_2(1/2-tp_1),\ t p_1p_2\big).
$$

Compute $Q$ by replacing $p$ by $q$. The loss for fixed $h,t$ is

$$
K(h,t)=D(P\Vert Q)+\tfrac12\sum_i p_i T_i(h),\qquad
p_i T_i(h)=d_i\phi(m_i)+p_i\{d_i^2/2+\log(q_i/p_i)\},
$$

where $d_i=m_i-n_i-h$. This follows by integrating the normal log density ratio over $Y_i>0$ and then conditioning on detection. Given the list, the measured depths are independent under each model. The list itself generally does not factor. A cell impossible under both laws contributes zero.

For the free-rate comparisons the second term stays fixed at each $h$.

1. Under independent visits let $a_i=p_i/2$. With separate probabilities $w_i$ minimize each binary divergence from $a_i$ to $w_i q_i$ by $w_i=\min(1,a_i/q_i)$.
2. With one common $w$ multiply the derivative of their sum by $w$ to obtain $\sum_i(wq_i-a_i)/(1-wq_i)$. It is strictly increasing. Use its first root or 1 if that comes first. With $b=q_1(1+a_2)$ and $c=q_2(1+a_1)$ the root is
   $$
   \frac{2(a_1+a_2)}
   {b+c+\sqrt{(b-c)^2+4q_1 q_2(1-a_1)(1-a_2)}}.
   $$
3. With a shared visit event at rate $w$, every nonempty list has mass proportional to $w$. Its conditional distribution given a nonempty list does not involve $w$. For $R(q)=q_1+(1-q_1)q_2$, match the chance of a nonempty list with $w=\min(1,R(p)/(2R(q)))$.

### Where to search for the rival scale

The lower bound from the conditional terms alone tends to infinity in either direction. They increase going outward beyond the interval of site-by-site matching shifts $m_i-n_i$. Add a second lower bound on list divergence by retaining just one site's report indicator. With free visit probability that site costs zero if $p_i/2\le q_i$, otherwise at least $D_\mathrm{Ber}(p_i/2\Vert q_i)$. Use the larger of the two single-site status bounds. This still increases weakly going outward. In an extreme example the conditional terms alone required evaluating tails beyond the program's chosen range. The extra bound supplied a finite search without those evaluations.

The matching shifts themselves can be **unsafe endpoints for the joint problem**. At $m=(-9,0)$, $n=(9,0)$ and $t=3/8$, the separate shifts are −18 and 0. The best common shift is near +0.47568. [The mathematical argument](visit-order.md) explains why an interior optimum cannot be assumed.

Derivative bisection supplies a candidate value. Check it over the entire bracket. The Gaussian likelihood for any report at fixed rates is $\exp(-h^2)$ times an integral of positive exponentials linear in $h$ over compatible latent readings. Thus its negative log minus $h^2$ is concave. This carries over to expected loss and to the infimum over rival visit rates. For positive depths alone the per-site curvature is a truncated normal variance, at most one. In every case a lower bound on a shift interval $[a,b]$ is
$$
\min\{K(a,t),K(b,t)\}-(b-a)^2/4.
$$
Take the chord of the concave function and add back the quadratic. The ordinary calculation subdivides until the value is within $10^{-10}$ nats of the remaining lower bound before roundoff. A bound on the minimum value does not give a corresponding error bound on $h$.

## Why there is just one crossing

Let $F_A(t)$ and $F_B(t)$ be the two minima for the **known** hidden-visit process. Both are continuous. A common compact shift interval suffices since the conditional lower bound is independent of $t$. No assumption of a unique minimizing shift is needed.

* At fixed $h$, both full laws are affine in $t$. Joint convexity of relative entropy gives convexity in $t$. Hence a value at any interior point admits a supporting tangent there. An upper bound throughout a schedule interval is the larger endpoint value at a **single** proposed shift.
* To bound the rival design from below, take a tangent in $t$ at the schedule midpoint for each end of a shift interval. Bound both tangents over the schedule interval and apply the quadratic correction above. Subdivide as necessary. Beyond $[-13,13]$, the conditional terms alone exclude a better answer for these two layouts.
* The [interval check](../../benchmarks/paired_certificate.py) covers $[0,0.46]$ with $F_A>F_B$ and $[0.461,0.5]$ with $F_B>F_A$. It checks the signs separately at 0.460068 and 0.460069. The verified margins there exceed $10^{-7}$ nats. The estimated differences are $+1.55\times10^{-6}$ and $-2.65\times10^{-6}$ nats.
* On $[0.46,0.461]$ first remove shifts whose values are uniformly worse than a feasible choice. On all remaining shift intervals, the fixed-shift slope in $t$ is less than 2 for A and greater than 3 for B throughout that schedule range. It suffices to check the upper endpoint in A and lower endpoint in B by convexity. For $t_1<t_2$ use a minimizer of A at $t_1$ to bound its increase from above. Use a minimizer of B at $t_2$ to bound its increase from below. Thus $F_A-F_B$ decreases strictly across this interval.

### A separate check with two global optima

Even the profile of one design can have a sharp change. Use $m=(-9,9)$ and $n=(0,0)$. The interval calculation checks the following inequalities.

* For every $0\le t\le4\times10^{-10}$ the loss at $h=4.39584$ is below 11.01 nats. All shifts in $[5.5,7]$ and outside $[-15.75,15.75]$ give higher loss.
* At $t=1.34\times10^{-10}$ the high region $[7,15.75]$ loses to that fixed low shift. At $1.40\times10^{-10}$ the low region $[-15.75,5.5]$ loses to $h=9$. The minimum over each closed interval is continuous in $t$. At some intermediate $t$ both regions therefore contain a global minimizer.
* At $t=4\times10^{-10}$ the minimum falls below 10.48 nats. At $10^{-10}$ it exceeds 10.90. The chord between the bounds at 0 and $4\times10^{-10}$ gives at most 10.8775 there. Minimizing over shifts has destroyed convexity in the schedule.

These extremely small joint probabilities test the optimization argument. They need no interpretation as realistic route choices.

## Replay and interpretation

Use standard Python from the repository root. The final command also needs the tested scientific environment.

~~~sh
python -IS benchmarks/paired_visits.py
python -IS benchmarks/paired_visits.py --csv
python -IS benchmarks/paired_certificate.py
python -m pytest -q tests/test_paired_visits.py
~~~

The CSV from standard output gives 26 comparisons. `fixed` holds $h=0$. The `minimum` column also optimizes $h$. Any free rival visit probabilities are fitted in both columns. `h`, `status`, `depth`, `rate1`, `rate2` and `gradient` refer to the adjusted solution. The rates are blank for fixed schedules. `two_depths` gives the unweighted conditional loss for two detections. Multiply its minimum by the chance of observing both detections before comparing with a separate fit for every list. `lower_h` and `upper_h` delimit the searched range. `gap` bounds the loss above the optimum before numerical error.

The certificate recomputes the likelihood using unnormalized densities. For example, with only the first reading $y$ available, the truth contributes $\phi(y-m_1)(1/2-tp_2)$ for $y>0$. With both present the factor $t$ cancels. With neither, use the first entry of $P$. The certificate uses independent fixed inputs, ignores proposed scores and bounds, and checks that the pieces cover the required intervals. It treats scalar subdivisions as exact decimals. It encloses $\pi$ by the alternating arctangent series in Machin's identity and each normal integral by an alternating expansion with a first-omitted-term bound after terms start decreasing. It widens decimal arithmetic outward, assuming the documented rounding of Python's `Decimal` arithmetic, exponential, logarithm and square root. Replay at 172 digits takes seconds. The two examples use different input constants and inequalities.

A separate reviewer integrated over compatible visit patterns, checked the free rates and found the same signs. Across the 24 shared checks the ordinary calculations agreed on fixed and minimized scores within $6\times10^{-15}$ nats using the tabulated values. The [tests](../../tests/test_paired_visits.py) include direct integrals, slope and symmetry checks, equality cases, invalid schedules and broken coverings. A critical reading found that a malformed two-ended object passed as a scalar could hide a gap in the original checker. Nominal cuts were scalar. The checker now rejects this input explicitly. We repeated the comparisons with 150, 200 and 300 digits and a separate positive-series check of intermediate probabilities and losses. A figure or a grid of computed scores alone would not verify the crossing.

**What remains open.** Compare jointly visited groups larger than a pair and different partitions of the same set of sites under one fitted scale. Distinguish planned routes known to the analyst from routes reconstructed after the fact. Preserve the all-blank likelihood even on an entire route with no record. For a field investigation, an independently dated search ledger could be more valuable than a denser collection of detections.
