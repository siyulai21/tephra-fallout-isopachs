# A named pattern and a survey-wide discrepancy count

**A model can make seven particular discrepancies more likely and seven or more discrepancies anywhere less likely.** This remains possible when every six-site distribution is identical in two models, including the continuous measurements, with positive dependence between reports. Agreement on all seven-site distributions forces the two differences to have the same sign for the fixed targets below.

[What the sites share](joint-reports.md) · [Exact calculation](../../benchmarks/report_selection.py) · [Enumeration tests](../../tests/test_report_selection.py) · [Portable checks](../../scripts/README.md#research-packets)

## State what was eligible first

Imagine sites visited once after a common fallout. For each site specify a threshold and the expected side before looking at the reports. A discrepancy means the reading falls on the other side. Use the same background information, thresholds, predictions and eligible sites under both laws. These are **invented** binary observations. The construction supplies no occurrence probability for a real eruption. A preserved minimum could reflect the way a bed was exposed, making a binary threshold model inappropriate.

For eight visits distinguish four questions.

| Question | Event |
|---|---|
| A named subset, with the eighth ignored | First seven disagree, whatever the eighth says |
| A specified complete pattern | First seven disagree and the eighth agrees |
| A conditional check | First seven disagree given that the eighth agrees |
| An extreme count in this survey | At least seven of the eight disagree, anywhere |

The last three can measure different aspects of an observed failure. Inspecting a list to select surprising sites, then withholding only those sites, does not erase selection. To test a survey-wide rule, identify the complete eligible frame and reporting law. Replay the visit, selection, refitting and threshold decisions that could vary in each replicate. If that is impossible, label a chosen-pattern check as retrospective. Report the conditioning and denominator. A fixed-probability diagnostic cannot resolve whether the selection mechanism is plausible.

## A numerical example

Let the log readings be relative to 1 cm. The eight smooth signs are $+,+,+,+,-,-,-,+$. Give site $i$ a smooth log margin $s_i(1-2p_i)$ with its fixed sign $s_i$. Add independent uniform errors on $[-1,1]$. The probability of disagreement is $p_i$ for $0<p_i<1/2$.

A fair common state $Z=\pm1$ sets the first seven probabilities to $q=1/5+Z/25$ and the eighth to $r=1/5-bZ$. Compare to using a fresh independent state per site with the same individual law. The latter preserves even the single-site continuous readings. The independent **flags** have the same law as using constant $p_i=1/5$. All smooth signs stay fixed, so the example needs no threshold refitting.

Given the shared state, the named pattern has probability $q^7(1-r)$. The count event has probability $q^7+7q^6(1-q)r$. Average before conditioning. The conditional named probability divides the averaged pattern by $4/5$. For a separate check take the count within the 70 vectors that have four negative readings. Weight those vectors by their probabilities.

| Probabilities per million | Named given eighth agrees | Exact pattern | Count ≥7 | Count ≥7 given four negatives |
|---|---:|---:|---:|---:|
| Independent states | 12.800 | 10.240 | 84.480 | 174.551 |
| Common state, eighth unaffected | 24.275 | 19.420 | 135.806 | 284.463 |
| Common state, $b=4/25$ | 28.593 | 22.874 | 62.365 | 148.913 |

The count probability is affine in $b$ and ties the independent value at $44753/400224$. The shared state alone dictates neither order. The first comparison matches one-site distributions. Can agreement at many more sites prevent a reversal?

## When agreement forces the same direction

Write $M_i$ for the probability that **all except** $i$ disagree, with $i$ unrestricted, and $H$ for all eight disagreeing. Then

$$
P(\text{named pattern})=M_8-H,\qquad
P(\text{at least seven})=\sum_i M_i-7H.
$$

Counting the last event this way corrects for including the all-eight vector eight times. If all $M_i$ match across models, changes in the two probabilities have the same sign, including a tie. The conditional probability also preserves that direction when the eighth agreement probability is fixed and positive. The named subset with the eighth ignored has probability $M_8$ throughout.

For approximate agreement, let $\Delta$ denote a difference of the two model probabilities. If $|\Delta M_i|\le e_i$ then

$$
|\Delta P(\text{at least seven}) - 7\Delta P(\text{named pattern})|
\le \sum_{i=1}^7 e_i+6e_8.
$$

Use verified simultaneous error bounds if estimating the terms. The two changes can still have opposite signs near zero.

For $n$ visits, fix an exact vector with $k$ discrepancies, $1\le k<n$. Let $A$ be its probability and $T$ the probability of at least $k$ discrepancies anywhere. If all $(n-1)$-site marginal distributions match, the change in each binary cell is the negative of the change in any cell differing by one bit. Summing these alternating changes with the binomial coefficients gives

$$
\Delta T=\binom{n-1}{k-1}\Delta A.
$$

The denominator for the conditional version of $A$ is the probability that the other $n-k$ agree. That too is fixed. This argument requires neither exchangeability nor independent errors. Conditioning the count on a second event that uses all $n$ reports changes the problem. At $k=n$ the count and pattern already coincide.

## Why matching through one fewer site is insufficient

The following construction is exact. It demonstrates possibility, even for small discrepancies, without asserting that a geophysical field must behave this way.

Let the opposition probability $Q$ be common to all sites. Given $Q$, draw independent flags with this probability. The flags are exchangeable and positively associated. In particular, the covariance of two flags is $\operatorname{Var}(Q)>0$. More generally, conditional product laws associate increasing functions, and their conditional means are increasing in the same scalar $Q$.

Suppose two mixing laws agree on moments through degree $n-2$. Then every set of up to $n-2$ flags has the same full distribution in both. Set $d=n-k$, $m=\Delta E[Q^{n-1}]$ and $h_*=\Delta E[Q^n]$. In $Q^k(1-Q)^d$ and the binomial upper tail, only the two highest powers contribute a difference. Expanding gives

$$
\Delta A=(-1)^d(h_*-dm),\qquad
\Delta T=(-1)^d\binom{n-1}{k-1}\left(h_*-\frac{nd}{n-1}m\right).
$$

A reversal requires $m\ne0$ and the **strict** inequality $d<h_*/m<nd/(n-1)$. Equality at either boundary produces a tie in one comparison. If one allows only a fixed probability or a restricted family of mixing distributions, such a ratio may be impossible.

### An explicit positive mixture

Choose $q_i=a+i t$ for $i=0,\ldots,n$ with $0<a<a+nt<1/2$. Begin with probabilities $w_i=2^{-n}\binom ni$. Define

$$
r=d+\frac{d}{2(n-1)},\quad
c=\frac{n(n+1)}2+\frac{na-r}{t},\quad
\epsilon=\frac{1}{2(1+n+|c|)}.
$$

The second law puts weight $w_i[1+(-1)^{d+n-i}\epsilon(i-c)]$ at $q_i$. The multiplier is strictly positive. The alternating binomial sum of a polynomial of degree below $n$ is zero by finite differencing. The sum with signs $(-1)^{n-i}$ for $i^n$ is $n!$, and for $i^{n+1}$ it is $n!\,n(n+1)/2$ by expanding in falling factorials. Thus the new law has unit mass, all required lower moments agree, $m=(-1)^d\epsilon n! t^{n-1}/2^n$ and $h_*/m=r$. Consequently $\Delta A>0$ and $\Delta T=-\binom{n-1}{k-1}\Delta A<0$.

For $k\ge2$ the conditional denominator also matches. For $k=1$ its change is $(-1)^{n-1}m>0$ and the numerator changes by half as much. The baseline conditional probability is a weighted mean of rates below $1/2$, so the conditional probability again increases. As a control replace $(i-c)$ by 1. All proper marginals now match, and the two differences have the same sign.

For eight sites, seven discrepancies, $a=1/25$ and $t=1/25$, the exact change in the named pattern is $63/1791992187500$. The count change is **minus seven times** that value. This very small example tests a logical implication. The earlier two-state case illustrates a larger effect under weaker matching constraints.

### Continuous measurements with the same lower-dimensional laws

Taking the smooth margin as a deterministic function of $Q$ would allow even its one-site distribution to reveal information about the mixing law. Instead, conditional on $Q$, each site independently chooses the high-rate margin with probability $(Q-a)/(nt)$ and the low-rate margin otherwise. Use the fixed reference sign and the two endpoint probabilities $a$ and $a+nt$. Uniform errors as above give conditional disagreement probability $Q$. Independent standard normal errors work too, with signed margins of magnitude $\Phi^{-1}(1-p)$ for endpoint rate $p$.

For each site the conditional joint law of margin and continuous reading is now **affine in $Q$**. Probabilities of arbitrary rectangles on $j$ sites are expectations of polynomials of degree at most $j$. Thus the full continuous distributions through $n-2$ sites match. This is a mixture of observations with the same independent measurement process at both endpoints. Joint Gaussianity of the entire field would be an additional restriction.

## When the signs are fitted

The proper-marginal result for one held block extends to a common prediction rule applied to the block's training information. A count across several refits can behave differently even when each site is excluded from its own prediction. See the [eight-site calculation and its sharp limits](report-refitting.md).

## Reproduce and challenge

~~~sh
python -IS benchmarks/report_selection.py
python -m pytest -q tests/test_report_selection.py
~~~

The [program](../../benchmarks/report_selection.py) uses exact fractions and recursions for counts. Only the first display is rounded. The [independent checks](../../tests/test_report_selection.py) enumerate all 256 observed vectors, every seven- or six-site projection as appropriate, both sides of the shared-state comparison and the exact tie. They also test every $1\le k<n$ through eleven sites. The first command works in the expanded text selection. The tests need a full checkout.

For new work, specify which information would make the statistical question answerable. For example, would the same sites be visited and their thresholds recorded if there were no visible ash? Would the predicted signs change if a reported bound changed? When predictions came from the same data, rerun the decision rule in simulations or find genuinely independent reports. A small probability for a chosen pattern alone cannot establish a failure of the predicted physical field.
