# How different must the two Enco volume distributions be?

[Four historical thresholds](README.md) · [Numerical limits](decisions.csv) · [Standalone calculation](../../../benchmarks/wrapped_angular/enco_coupling.py) · [Checks](../../../tests/test_enco_coupling.py)

Even if paired as favorably as possible, **at least 0.86519%** of historical Enco predictions under the original transport law exceed their planar-normalized counterparts by a factor greater than 100. An extreme fraction can dominate arithmetic means. This comparison asks about the fraction itself.

This is a post hoc consequence of the published numerical brackets. Let $X$ be a random integrated volume from the full original Enco law and $Y$ one from its full planar-normalized alternative. A *coupling* is any joint law with those two marginals. Pairing ranks, pairing independent draws or sharing random inputs are examples when each marginal is preserved. We have no physical pairing of two eruptions.

| Comparison | Fraction forced in every coupling, rounded down | Witness thresholds for $X$ and $Y$, km³ |
|---|---:|---|
| $X>Y$ | 1.49604% | 10,000 and 10,000 |
| $X>100Y$ | 0.86519% | 1,000,000 and 10,000 |
| $X>10^6Y$ | 0.21844% | Earth volume and 1,000,000 |

The last comparison concerns a physically impossible tail of the model. No claim about observed fallout, the current default fit or the correctness of either transport follows. The three events are nested, so the percentages cannot be added. The two-site comparison [elsewhere](../enco-joint/README.md) asks a different question about numerical storage within one law.

## One calculation by hand

Take the smaller original-model survival floor and the larger normalized-model survival ceiling over the nominal and adverse rows, using the recorded decimals. The mass with $X>10^6$ km³ is at least 0.0136051591867006. At most 0.004953178205490816 can have $Y>10^4$ km³. Even if the latter accounts for as much of the former as possible, at least 0.008651980981209784 must have $X>10^6$ and $Y\le 10^4$. This proves the middle row.

## What can four thresholds alone settle?

At increasing positive thresholds $t_i$, write $L_i$ for the floors on $\Pr(X>t_i)$ and $U_i$ for the ceilings on $\Pr(Y>t_i)$. Each sequence decreases, with $L_i\ge U_i$ in this application. The tightest guaranteed lower bound on $\Pr(X>rY)$ for $r\ge1$, **using only these constraints**, is

$$
d(r)=\max\big(\{0\}\cup\{L_i-U_j : t_i\ge r t_j\}\big).
$$

The subtraction above proves the inequality. Equality of the two thresholds after scaling still forces a *strict* volume difference because $X$ exceeds its threshold strictly. Sharpness refers to the class of all laws satisfying the brackets, not the specific posterior fields. The separate minima need not occur for the same pairing.

Here is a construction. Take a uniform upper-tail rank $u$ in $[0,1)$. Set $X$ just above its highest threshold with $u<L_i$, using the first threshold itself if none applies. Give $Y$ the rank $v=(u-d)\bmod 1$ and set it at the lowest threshold with $v\ge U_j$, or twice the final threshold if none applies. The shift preserves uniform ranks and the resulting marginal survivals hit the respective floors and ceilings. Use a positive increment small enough to preserve strict inequalities between thresholds and their scaled versions.

For $u\ge d$, a violation would require a crossed $t_i$ for $X$, a ceiling $t_j$ for $Y$, and $t_i\ge r t_j$. Then $v=u-d<L_i-d\le U_j$, contradicting the choice of $Y$. Only a set of ranks of mass $d$ can violate the ratio. The [script](../../../benchmarks/wrapped_angular/enco_coupling.py) constructs the finite pairs and checks every weight, threshold and ratio as rational numbers.

## A bound without a chosen factor

At a volume threshold $s$, the probability that exactly one model exceeds $s$ is at least the absolute difference of the two survival probabilities. Integrate that inequality over $d\log s$. For a fixed pair, the interval of mismatched decisions has log length $|\log(X/Y)|$. On $(t_i,t_{i+1})$, the first survival is at least $L_{i+1}$ and the second at most $U_i$. Hence

$$
E|\log(X/Y)|\ \ge\ \sum_i\max(0,L_{i+1}-U_i)\log(t_{i+1}/t_i)
=0.07019723\ldots
$$

The right side is an infimum using these four thresholds, with no smoothness or shared-label information. Use a common rank $u$. Count the thresholds passed where $u<L_i$ or $u<U_i$ respectively. The first count is at least the second. When they coincide, give the two volumes the same value in their common bin. Otherwise put $X$ just above the bottom of its bin and $Y$ at the top of its bin. As the increment tends to zero, a full gap from $t_i$ to $t_{i+1}$ contributes precisely for ranks $U_i\le u<L_{i+1}$. Additional log length tends to zero. The explicit witness in the replay is within $10^{-12}$ natural log units of this limit. The calculation uses decimal arithmetic for logs, and exact fractions for the probability comparisons.

## Check in a short session

From the root, using only Python 3.11 or 3.12, run

~~~sh
python -IS benchmarks/wrapped_angular/enco_coupling.py
~~~

The script pins the [numerical limits](decisions.csv). It checks the consequences of the published bounds. It cannot certify the original floating-point calculations or their physical assumptions. The [full replay](README.md) explains how to examine those calculations. With the test environment run `python -m pytest -q tests/test_enco_coupling.py` to check the inequalities against every permutation of two three-observation samples in four bins, including exact ties, and a separate nearly tied case.
