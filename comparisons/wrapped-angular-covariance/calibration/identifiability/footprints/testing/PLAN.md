# Can randomization evade a worst-case isopach bound?

[Original theorem and comparison](../PLAN.md) · [Original 30 rows](../summary.csv)

## Scope and previous exposure

This is a **post hoc** lower bound for the [earlier 95% problem](../PLAN.md#if-5-failure-is-allowed-separately-at-each-field). All original results are known, including 15 guarantees, 5 impossibilities and 10 open cases at factor 1.10. Keep every original comparison unchanged. The weak binomial obstruction motivated this extension. Applying its replacement with one raised band and $n=m+1$ to the published factors already suggested four of the ten could be settled. No search across numbers of bands or pairs of hypotheses preceded this specification. The examples are selected methodological tests without any field evidence or eruption model.

Retain exactly the same oracle and class. Normalize thickness by the exterior ceiling $M$ so the exterior has area one, thickness $T\in[0,1]$, mean at least $\mu$ and total $v=c+E T$ including the known contribution $c$. Parameters $c,\mu$ below use these normalized units. Each of at most $m$ queries returns the complete set $\{T\ge t\}$ at its chosen level, including all equality cases and all geography. Each fixed field must have probability at least $19/20$ of a reported estimate in $[v/F,Fv]$. There is no requirement that a common event of probability $19/20$ work for all fields. Randomization belongs to the procedure and is independent of the field.

## Equal volume increments on unequal areas

Fix any $n>m$. Use the optimal **deterministic** $(n-1)$-query construction from [the earlier proof](../PLAN.md#a-sharp-answer-without-a-failure-allowance), with levels $0=t_0<t_1<\cdots<t_n=1$, parameter $a$ and hostile continuous density. Let $p_i$ be its area mass in band $i$, $0\le i<n$, and let $\Delta_i=t_{i+1}-t_i$. The product $p_i\Delta_i$ is constant. At $a=1$ it is $1/n^2$. Otherwise put $h=1/(a^n-1)$ and $C=h(h+1)$, positive even for $a<1$. Since $h+t_{i+1}=a(h+t_i)$,

$$
p_i\Delta_i
=\frac{C\Delta_i^2}{(h+t_i)(h+t_{i+1})}
=C\frac{(a-1)^2}{a}.
$$

Assign disjoint fixed pieces of these areas. This is possible on the nonatomic region, for instance concentric strips of the specified area ordered from outside inward. Include each boundary in one specified piece. For a binary vector $b$ give piece $i$ thickness $t_i+b_i\Delta_i$. All resulting fields are admissible. The all-low mean is the lower rectangle sum $\ell_*=f_{n-1}(a)\ge\mu$. All-high gives $u_*$ with $(c+u_*)/(c+\ell_*)=K_{n-1}$. Writing $d=K_{n-1}-1$, the field with $r$ high pieces therefore has total

$$
v_r=(c+\ell_*)\left(1+\frac{rd}{n}\right).
$$

These fields have atoms even though the density used to choose their areas does not. Every threshold can depend on at most **one bit**, since a piece's two thicknesses give different responses exactly when $t_i<t\le t_{i+1}$. This remains true at every band edge, including 1. Revealing a high value on one piece cannot constrain its neighbour by radial monotonicity because either choice for the neighbour remains possible.

## A direct obstruction with one baseline

Compare the all-low field with alternatives turning on exactly $s$ bits, $1\le s\le n$. If $F^2<1+sd/n$, their acceptable estimate intervals are disjoint. Fix any procedure seed that succeeds on the baseline. Its full adaptive transcript checks at most $m$ bits. At least $\binom{n-m}{s}$ of the $\binom ns$ alternatives give **every same answer** at that seed, so all these alternatives fail. The fraction of procedure seeds succeeding on the baseline is at least $19/20$. Average the alternative failure probabilities over this fixed list of fields. Their average is at least

$$
\frac{19}{20}\frac{\binom{n-m}{s}}{\binom ns}.
$$

The binomial coefficient is zero if the requested subset is too large. A valid guarantee requires this average to be at most $1/20$. Thus whenever the missed fraction is strictly greater than $1/19$ we must have $F^2\ge 1+sd/n$. Equality of the fraction to $1/19$ does not suffice. For $s=1$ the condition reads $n>19m/18$. It includes $n=m+1$ for $m\le17$. This proof uses no simultaneous success assumption.

## Two counts and an exact test

Take $0\le r<s\le n$. In the first hypothesis put a uniform distribution on the fields with exactly $r$ high pieces. In the second use exactly $s$. These distributions are mathematical devices for bounding uniform success. The fields themselves stay fixed during the queries. The experiment still pays for every query, and no geological prior has been assumed.

Any adaptive transcript can be simulated under both hypotheses by the same algorithm from an independent procedure seed and an ordered sample of $m$ bits drawn without replacement. Run the procedure using its seed. On the first query revealing a particular bit, use the next sample and store that value. On repeated queries use the stored value. At other levels supply the known constant response. The geography of the answered set follows from the fixed partition and the single possible revealed bit. Given any history, the as yet undisclosed bits are exchangeable under either hypothesis. This proves by induction that the simulation reproduces the law of all responses, even if the procedure stops early. Giving it the entire ordered sample can only add information. The order conditional on its number $J$ of highs is uniform for both hypotheses. Therefore a randomized test using only $J$ can reproduce the two error probabilities of any classifier based on the whole procedure.

If

$$
F^2<\frac{v_s}{v_r}=1+G(n,r,s),\qquad
G(n,r,s)=\frac{(s-r)d}{n+rd},
$$

the two intervals of acceptable estimates are disjoint. Reject the lower hypothesis when the estimate is in the upper interval. Uniform success implies **size at most $1/20$ and power at least $19/20$**, under the two respective uniform lists. Both conditions are necessary. They are not sufficient for volume recovery over the class.

The counts have probability numerators
$$
A_j=\binom rj\binom{n-r}{m-j},\qquad
B_j=\binom sj\binom{n-s}{m-j}
$$
over $D=\binom{n}{m}$. The likelihood ratio increases with $j$ wherever both are positive. Between two consecutive points in that overlap it is multiplied by
$$
\frac{s-j}{r-j}\frac{n-r-m+j+1}{n-s-m+j+1}>1 .
$$
Only lower indices can be exclusive to the first hypothesis, and only higher ones exclusive to the second. An optimal randomized test spends the type I budget on the highest $j$ first. Indeed moving any mass from a lower likelihood ratio to a higher one while preserving size cannot decrease power. Include replies possible only in the upper hypothesis at no cost.

Choose $z$ with $A_z>0$ and $20\sum_{j>z}A_j<D\le20\sum_{j\ge z}A_j$. Reject above $z$ and at $z$ with probability $(D-20\sum_{j>z} A_j)/(20A_z)$. This maximizes power, so if
$$
20 A_z\sum_{j>z}B_j+(D-20\sum_{j>z}A_j)B_z <19D A_z
$$
then $F_{95,m}^2\ge 1+G(n,r,s)$. Equality in this integer test gives no obstruction. The squared-factor bound is weak at equality because a single estimate may then work on both fields.

For $r=0$ the greatest power is $1-(19/20)\binom{n-s}m/\binom nm$. This is the direct missed-subset calculation, which will also be evaluated independently. For fixed $r$, the rejection function is nondecreasing in $J$. Coupling uniform high sets by successively adding one random piece shows that power cannot decrease with $s$. It suffices to retain the largest failing $s$ for each $n,r$ because its $G$ is also largest there.

## How to stop a search over all $n$

For a missed fraction greater than $1/19$,
$$
1/19<\binom{n-s}m/\binom nm\le (1-s/n)^m\le e^{-ms/n},
$$
so $s/n<3/m$. It follows that $G(n,0,s)\le C_0d$ with $C_0=\min(1,3/m)$.

For the two-hypothesis test let $\Delta=(s-r)/n$. A threshold halfway between $r/n$ and $s/n$ on $J/m$ controls each error by $\exp(-m\Delta^2/2)$. For completeness, under either hypothesis of proportion $p$ the moment generating function of $J$ is the average of products of $m$ distinct entries of the list $e^{\lambda b_i}$. This is at most the $m$th power of their arithmetic mean. Averaging the largest and smallest entries leaves their sum fixed and weakly increases their product, hence weakly increases the average of products. Repeating this operation makes the list converge to its mean, as the sum of squared deviations decreases by half the squared range at each step. Now $\log(1-p+pe^\lambda)-p\lambda$ has value and derivative zero at zero and second derivative at most $1/4$. Thus the centered log moment generating function is at most $m\lambda^2/8$. Exponential Markov bounds with $\lambda=\pm 2\Delta$ prove the claimed errors. Since $e^3>20$, the two-error requirement can be achieved whenever $\Delta^2\ge6/m$. Consequently every failing pair satisfies $G(n,r,s)\le C_1d$ with $C_1=\min(1,\sqrt{6/m})$.

The exact deterministic optimum $K_{n-1}$ is nonincreasing in $n$ because one can ignore extra levels. Moreover $d\le 1/[n(c+\mu)]$ by uniform spacing. For all $n>m$ these give separate analytic upper bounds **on the gains from these obstructions**, not on the minimax error,

$$
G(n,0,s)\le\frac{3}{m(m+1)(c+\mu)},\qquad
G(n,r,s)^2\le\frac{6}{m(m+1)^2(c+\mu)^2}.
$$

Thus this one-baseline construction gives at most order $m^{-2}$ for fixed inputs. The two-count construction is at most order $m^{-3/2}$, consistent with the earlier 95% upper rate. Neither upper limit proves that its rate is achieved by this lower construction.

An attained lower bound for a gain and an upper limit on $d$ at $n$ suffice to exclude every later number of pieces whenever $C_i$ times that upper limit is no greater than the incumbent. This eventually happens for either comparison, since a positive gain exists already at the first $n>19m/18$.

## Fixed checks and reporting

Use the ten rows with `status95=unresolved` in [the original summary](../summary.csv), SHA-256 `03b50ee10ae0125e0a1d6a7c5a686e8e6cab463ef6fc8f2d90e6864e9fc8042b`, and [the receipt](../receipt.json), SHA-256 `a05c4ab7375e6e20b3f237644aeed3e8eb75e6608918aeeb3baa51893a691ae0`. Recheck the primary inputs and original statuses first. No trial data, new field experiments or simulations. No adjustment of the original $m$, level rule or failure probability.

1. Before the assigned comparisons check hostile masses, both signs of $h$ and the uniform case, area constraints, volume increments and equality at the ceiling. Enumerate a small adaptive example including repeated and unused probes, test the resulting conditional laws and compare the best test with brute force on small alphabets. Verify both strict inequalities including the $1/19$ boundary. Check $e^3>20$ by an exact Taylor sum.
2. For each case proceed in order $n=m+1,m+2,\ldots,256$ at most. Use the same normalized rational progression bounds as in the [original calculation](../REPLAY.md). Evaluate the direct obstruction and both hypotheses. For each $n,r$ retain the last failing $s$ and its power or the absence of a failure. Verify the boundary against the next $s$ where applicable. Check that $r=0$ gives exactly the direct comparison. Keep every visited $n$. Use exact integers for the test and stopping comparisons, squaring where necessary. Check the stated uniform and analytic gain bounds. A smaller $d$ gives a lower gain at every pair. Enclose both maxima using the two endpoints for $d$. In ties use the first in increasing $n,r,s$ for the corresponding witness.
3. Stop at the first tested $n$ where **both** exclusions hold. If this does not occur within the limit, report only a lower bound from visited witnesses and the remaining analytic upper, without claiming exhaustion. No extension by inspecting a case. Reconstruct gains independently using the equivalent probabilities $\binom mj\binom{n-m}{r-j}/\binom nr$ for the first list and the same expression with $s$ in the second. Preserve the decisive integer signs, arithmetic brackets and every failure.
4. Report the direct, two-count and original binomial lower bounds separately, including the winning $n,r,s$ for any claimed improvement. Use the best lower limit and unchanged earlier sufficient upper. A result below the required test power rules out factor 1.10 only when the certified squared-factor lower bound is **strictly greater** than $121/100$. Preserve undecided rows and both registered and supplemental decisions. Use outward decimal limits at 24 places or more. Resolving this lower-bound comparison cannot establish how well a numerical fitting method works on a volcano.
