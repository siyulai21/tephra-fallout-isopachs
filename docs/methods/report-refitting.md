# When forecasts reuse other sites

**A held-out prediction at every site does not make the survey errors independent.** In an artificial eight-site survey, two models agree on every seven-site distribution of raw observations. A particular set of seven errors becomes less likely while seven or more errors anywhere become more likely. The effect arises when we combine forecasts trained on overlapping groups of reports.

[Fixed predictions](report-selection.md) · [Additional model assumptions](report-extension.md) · [Exact calculation](../../benchmarks/report_refitting.py) · [Independent checks](../../tests/test_report_refitting.py)

## What a validation study should retain

Suppose the question is whether preserved beds exceed a fixed threshold. Use the survey’s actual eligibility and measurement conventions. A possibly incomplete section can leave the binary outcome unknown. These examples assume a recorded binary answer at every eligible site.

* Decide which sites could enter, what predictors could use and when the threshold and test population were chosen. Specify what happens on a tie. Keep the identity, training sites and held group for every prediction.
* Distinguish one named pattern of errors from **any** pattern with a large count. Record which observations or visits were conditioned on. Keep the count and its denominator alongside the individual outcomes.
* For one fixed held block, compare probabilities on that block given the training reports. For a count over several refits, simulate the entire survey jointly and rerun the same fitting and selection procedures. Reusing a training report can create dependence even if the individual observations are independent given a common parameter. A model chosen after inspecting the failures requires a separate validation design.

The example tests a logical implication. It supplies no probability for a real survey. Neither a coherent Gaussian thickness field nor the treatment of bounds in the fitted model is assumed.

## A fixed held block has a guarantee

Two laws agree on every **proper marginal** if they give the same joint distribution for any set of sites that leaves at least one site out. Let $X$ be the raw binary vector. Fix a set of $b$ held sites. For any training vector of positive probability the two conditional laws on the held block still agree on all proper marginals. Indeed, combining the training set with a proper subset of the held block still omits a site. Divide the matched joint probabilities by the matched training probability.

Use the same deterministic prediction rule given those training reports. Converting each held observation to an error flag just relabels its two outcomes. For any specific complete error pattern with $k$ errors in the block, call its probability $A$. Let $T$ be the probability of at least $k$ errors in the block. For $1\le k\le b$ the two model differences satisfy

$$
\Delta T = \binom{b-1}{k-1} \Delta A .
$$

To see why, sum the changes for two patterns differing in one bit. The sum is zero because one marginal agrees. Each flip therefore reverses the sign. Summing the alternating coefficients over counts $k$ to $b$ gives the identity by Pascal's rule. Averaging over the common training law preserves it. The argument also works with independent common randomization after conditioning on the random choices. Using different fitted rules for the same training vector can invalidate the premise.

Each fold can have this guarantee while the **pooled** vector of errors does not. Reports used for training in one fold can be scored in another. Conditioning on every training outcome at once can leave no randomness for testing.

## A complete eight-site example

For each site let 1 mean above 1 cm and 0 at or below 1 cm. Given a common rate $Q$, take the raw reports independent Bernoulli($Q$). Put $Q_i=(i+1)/10$ for $i=0,\ldots,8$. Compare these two probability distributions on the nine rates.

$$
w_i^\pm = (10-i)/54 \;\pm\; (-1)^i \binom{8}{i}/1024 .
$$

All weights are positive and each set sums to one. For a particular raw vector with $r$ positives its conditional probability is $Q^r(1-Q)^{8-r}$. The alternating binomial sum is an eighth finite difference. It vanishes on every polynomial of degree below eight. Thus all proper marginals agree, and the change from the minus law to the plus law at that vector is $(-1)^r c$ with $c=2\cdot 8!/(1024\cdot 10^8)=63/80{,}000{,}000$. One can also draw a continuous depth independently on (0,1) or (1,2) cm according to each reported sign with the same within-class distribution in both laws. Their continuous proper marginals then match too.

Use the strict majority of the designated training reports. Predict 0 on an empty set or a tie. For these two laws this is the unique conditional mode for each possible training vector of up to seven other sites. To check, sum $w_i Q_i^j(1-Q_i)^{d-j}(2Q_i-1)$ over the nine rates for each training size $d$ and number of positives $j$. Its sign is positive exactly when $2j>d$, with no zeros. In particular the positive probability is $7/18$ before observing any site, $3/10$ given a single 0 and $37/70$ given a single 1. The calculation uses just the declared reports, with no observation used in its own forecast.

Let $A$ now refer to the first seven wrong **and site 8 correct**, $H$ to all eight wrong, and $T$ to at least seven wrong anywhere. Divide every change by $c$.

| Training rule | ΔA/c | ΔH/c | ΔT/c |
|---|---:|---:|---:|
| Fixed predictions, all 0 | −1 | +1 | −7 |
| First seven use site 8, site 8 predicted beforehand | −1 | −1 | +5 |
| Two halves, each trained on the other | −2 | +2 | −14 |
| Partner and opposite group | −2 | +18 | +2 |
| Same count law, different identities | −4 | 0 | 0 |
| Leave one out using all seven others | 0 | +70 | +70 |

The first new example arose from a short-session exercise. Independent review established the one-block distinction and found the partner construction in an exploratory search over 127 nonempty sets of offsets on an eight-position circle. The proofs and complete enumerations below establish existence. The examples were chosen for this purpose. They cannot estimate how frequently pooling causes reversals.

### A symmetric reversal

Split the sites into two groups of four and pair the sites within each group. Each prediction uses its own partner and all four reports from the opposite group. Every site plays the same role. If the opposite group splits two against two, the prediction copies the partner. Otherwise it follows the majority in the opposite group.

* For all eight to be wrong, the groups can be polarized in opposite directions (two vectors). Otherwise each pair must disagree, giving $2^4=16$ more vectors. All 18 have four raw positives, hence $\Delta H=18c$.
* With exactly seven wrong, neither group can split two against two. Such a split would give the other group an even number of errors, hence four, forcing both groups to split and both error counts to be even. For any specified correct site, its group must instead split three against one and the other group must be unanimous. There are two raw vectors, with three and five positives. Each named pattern therefore has change $-2c$.

It follows that $\Delta T=(18-8\cdot 2)c=2c$, even though $\Delta A=-2c$. At $Q=1/2$ each site has error probability one half. All eight are wrong with probability $18/256$ given that rate. Multiplying eight marginal probabilities would give $1/256$. Even specifying the shared rate leaves dependence introduced by refitting.

If the eighth site's error is ignored, the first seven being wrong is the event $A$ **or** $H$ and the change is $16c$. Conditioning on the eighth site being correct instead gives the same event for $A$ and $T$ within that subset. The conditioning probability in the paired construction is $6416/9375$ under both models. State which probability is at issue.

### Same counts, different identities

An extreme counterexample uses the following prediction vector, with logical AND for a two-site majority.

$$
(x_2,x_1,x_8,x_1\wedge x_3,x_6,x_5,x_5\wedge x_6,x_1).
$$

Whenever $x_1\ne x_3$, flip $x_8$. This exchanges the error flags at sites 3 and 8 while reversing raw parity. When $x_1=x_3$, flip sites 1, 2, 3, 4 and 8. This preserves all error flags and reverses raw parity. The pairings cancel the probability changes at **every** total error count. Yet the four raw vectors giving pattern $A$ all have odd parity. Its probability changes by $-4c$. The single-site error rates also agree. No loss based only on the total count can distinguish the two laws here.

### What survives regional weighting?

In the `same counts` example, let $L=\sum_i v_i E_i$ for fixed nonnegative costs $v_i$ and error flags $E_i$. Let $G(z)=E\prod_i z_i^{E_i}$. The signed difference between the two synthetic laws factors as

$$
\Delta G=4c\,z_5z_6(z_3-z_8)(1-z_1z_2)(1-z_4)(1-z_7).
$$

For a direct check, sum the monomials with raw signs $(-1)^{|x|}$. The block of sites 5, 6 and 7 contributes $-2z_5z_6(1-z_7)$ by summing site 7 first. In the other block summing site 2 gives $(-1)^{x_1}(1-z_1z_2)$ and summing site 4 gives $(-1)^{x_1x_3}(1-z_4)$. After summing site 8 the equal pairs $(x_1,x_3)$ cancel. Each unequal pair leaves $z_8-z_3$. Multiply the blocks and scale by $c$.

Set $z_i=\exp(tv_i)$. The first three moments agree. The fourth changes by

$$
\Delta E[L^4]=-96c(v_3-v_8)(v_1+v_2)v_4v_7.
$$

For nonnegative costs the product vanishes exactly if $v_3=v_8$, $v_1=v_2=0$, $v_4=0$ or $v_7=0$. In each case the moment-generating functions of $L$ agree for every $t$, so the entire loss distributions agree. For strictly positive weights the loss distributions therefore agree exactly when sites 3 and 8 have equal cost.

Choose $a>b>0$. Charge $a$ to errors in a specified group $J$ of four sites and $b$ elsewhere. With $W=4(a+b)$, loss of at least $W-b$ permits at most one correct prediction, and then only outside $J$. The only changes among these patterns are $+4c$ for site 3 alone correct and $-4c$ for site 8 alone correct. Therefore

$$
\Delta P(L\ge W-b)=4c\big(1\{8\in J\}-1\{3\in J\}\big).
$$

Among the 70 choices of $J$, 20 have each nonzero sign and 30 give zero. For the first four sites and $b=1$, keeping the threshold **fixed at 11** instead gives $-4c,0,+4c$ at $a=2,3,4$. The order of the costs never changes. Setting $b=0$ also changes the event. Only four of the 70 high-cost groups then give different loss laws, since a nonzero product requires sites 4 and 7, one of 1 and 2 and one of 3 and 8. Loss at least $W$ requires all four expensive sites to be wrong. The coefficients for those four-site products give two positive and two negative contrasts at this threshold. With these laws $4c$ is 3.15 per million. The size has no field interpretation. The examples were chosen after inspecting the predictions. To revisit a regional question preserve site identities, group membership, prediction inputs and error vectors alongside the count. Choose a defensible loss and threshold before a prospective test.

## Recover the sharp range

Let a reference law $p_0(x)$ be known on the full binary cube. Suppose its proper marginals are exact constraints on rival laws. Adjacent-cell cancellation implies all possibilities have the form

$$
p_t(x)=p_0(x)+t(-1)^{|x|},
\qquad
-\min_{|x|\text{ even}} p_0(x) \le t \le \min_{|x|\text{ odd}} p_0(x).
$$

Here $|x|$ counts positive reports. Every indicated $t$ preserves nonnegativity, total probability and all proper marginals. These limits are sharp **over binary laws**. Additional model restrictions can narrow them. Exact empirical marginals taken from different samples need not even be compatible. The code starts from an actual feasible distribution.

For a common deterministic procedure, let $F(x)$ be its vector of error flags. For an error pattern $e$ the slope with respect to $t$ is

$$
d(e)=\sum_{x:F(x)=e}(-1)^{|x|}.
$$

Sum the slopes over all patterns in an event. This gives its change per unit $t$. A single event probability with nonzero slope would identify $t$ if known exactly. A common shift applies to the entire distribution. Combining independently chosen extremes of different probabilities can describe an impossible law.

At the midpoint of the two mixtures, the unrestricted interval is $[-529111/300000000,183733/100000000]$. With partner training, the attainable pairs $(A,T)$ form the line segment joining

$$
(4763/600000,4763/75000)
\quad\text{and}\quad
(2761/3750000,1060631/15000000).
$$

For a nontrivial feasible interval, **all proper error marginals** agree precisely when $d(e)=a(-1)^{|e|}$ for a constant $a$. Apply the same adjacent-cell cancellation to the error table. Either each error pattern gets equal numbers of even and odd raw vectors ($a=0$), or the map is bijective and preserves or reverses parity uniformly. Indeed, any nonzero integer $a$ requires every error pattern to have at least one preimage, and the two cubes have the same size. This criterion is sufficient for the count identity. Particular counts can also satisfy it by cancellation, as in the two-halves example.

## Reproduce or extend

~~~sh
python -IS benchmarks/report_refitting.py
python -m pytest -q tests/test_report_refitting.py
~~~

The first command works with the script and standard Python 3.11 or 3.12. In `profile`, index each vector by an integer, with bit 0 for site 1 and bit 7 for site 8. Supply one exact mass per raw vector and a prediction word at each vector. The routine checks that toggling any one report leaves that site's prediction unchanged. That check cannot prove a real selection procedure was independent of held outcomes. Each `event` returns a probability at the reference and its slope. The implementation enumerates all $2^n$ words, so use small designs.

The tests require the checkout. They enumerate the observations directly, including all 4,096 rules on three sites that omit each site's own report. [Which assumptions narrow the bounds?](report-extension.md) examines shared reporting rates, larger exchangeable populations and a procedure which recomputes its prediction rule under each law. For a further test, let the loss used to choose the predictions vary between sites. Fix that choice before comparing regional error costs. Keep the trained rule and the evaluation loss distinct.
