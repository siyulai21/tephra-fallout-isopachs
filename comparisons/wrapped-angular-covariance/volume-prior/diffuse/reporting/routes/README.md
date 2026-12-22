# Which survey records distinguish a broad fallout deposit?

**Including the outer two rings made the layout ranking insensitive to how we paired neighboring stations.** With only the inner six rings, changing the pairs on just one ring switched the preferred layout. The latter result is exploratory.

We compared two synthetic fallout fields with bulk volumes of 50 and 121.31 km³. Each layout has 12 sectors on each of eight rings, with different station positions within those sectors. We know all planned positions. Each has a 50% chance of a visit. Unless a visit log survives, we see only exact depths reaching 2 mm. A blank can mean no visit or a thinner deposit. The reader knows the visit law. These conditions let us compute how much information survives **before** observing any survey.

[Design](PLAN.md) · [Score ranges](ranges.csv) · [Layout comparisons](gaps.csv) · [Calculation](../../../../../../benchmarks/wrapped_angular/volume_routes.py) · [Small examples and tests](../../../../../../tests/test_volume_routes.py)

![Comparison of recorded visits and five hidden visit rules in the 96-station and outer 24-station surveys](routes.svg)

## What fixes the ranking?

A higher score means the true deposit is easier to distinguish from its rival in expected log likelihood. For the primary comparison the broad deposit is true. The rival can multiply its thickness everywhere by **one** factor chosen to minimize the expected score. The table gives nats per planned survey. Ranges span every allowed adjacent pairing and carry no confidence level.

| Search and record | Layout 72437 | Layout 191411 | Layout 333667 |
|---|---:|---:|---:|
| Visits logged, including thin results | 0.52951 | 0.46662 | 0.36225 |
| Independent stops, detections only | 0.44363 | 0.38325 | 0.30123 |
| Exactly one visit per pair | 0.51527–0.52600 | 0.45681–0.46168 | 0.35388–0.35597 |
| Both neighbors or neither | 0.47136–0.47918 | 0.40967–0.41252 | 0.32626–0.33122 |
| Whole rings visited or skipped | 0.52936 | 0.46638 | 0.36223 |
| Whole angular sectors visited or skipped | 0.52951 | 0.46662 | 0.36225 |

**All 96 sites.** When comparing layouts under the same rule, even allowing their pairings to differ, 72437 beats 191411 by at least 0.05358 nats. The order 72437, 191411, 333667 holds in both directions with or without scale adjustment. Erasing the visit log costs 16.2–17.9% under independent visits for the broad truth. It costs less than 0.053% when whole rings are visited. With whole sectors the loss is below our resolution. A near-certain inner detection effectively tells the observer which outer sites were visited on the same route.

**Outermost 24 alone.** At fixed scale the ordering stays the same. Once the rival can adjust its amplitude, 191411 leads, followed by 333667 and 72437. This holds for both truths and all four pairings of the two rings. Under independent visits and broad truth the scores fall from 0.5272, 0.4478 and 0.3545 to 0.0477, 0.0881 and 0.0562 in the original column order. Much of the difference between the outer profiles on layout 72437 can be matched by changing a single amplitude. Inner depths constrain that change in the full survey. The outer-only calculation uses no information about inner visits.

**Inner 72 alone, exploratory.** A separate reader tried the six-ring subset and saw two opposite outcomes. We then exhausted all 64 matchings. When paired sites are visited together, keep the same starts in both layouts. Across all 32 choices on rings one through five, starting ring six with sectors 0–1 favors 333667. Starting it with 1–2 favors 191411. For broad truth the adjusted difference 191411 minus 333667 ranges from −0.000182 to −0.000163 in the first case and +0.000100 to +0.000119 in the second. The same switch occurs at fixed scale and under the smaller truth. These differences are small. They show that a ranking can depend on a route decision even with the same expected number of visits.

These results concern three previously studied layouts for one pair of synthetic deposits. A higher expected log ratio does not guarantee a lower classification error or better volume recovery. The rules give equal **expected** station counts. Travel costs, variation in the realized count, correlated errors and adaptive searches could all change the comparison.

## Why the single-pair result changes with a shared scale

At half effort, [the two-site rule](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/visit-order.md) favors visiting both or neither over exactly one if the rival can choose its own scale for that pair and the within-pair profiles differ. Yet on all 96 sites every exactly-one design here beats every both-or-neither design within each layout. Fitting a different shift to each pair would erase information about **differences between routes**.

A four-stop example developed during review isolates this effect. In noise standard deviations above the threshold take true means $(0,0,0,0)$, rival means $(1,1,-1,-1)$ and pairs of successive entries. If the team visits exactly one per pair, a blank hides which twin fell below threshold. Both twins have identical probabilities under each model. Learning the identity adds no information. If both are visited or skipped, a blank mixes a skipped pair with a visited pair of thin readings. At every common shift at least one pair has different probabilities of two thin readings under the two fields. Combining these histories strictly loses information at the logged optimum. The exactly-one rule therefore has higher minimized information.

With rival means $(1.1,0.9,-0.9,-1.1)$, optimizing each pair alone gives 0.00250 nats for exactly one and 0.00409 for both or neither. Fitting the pairs jointly reverses the comparison to **0.81231 versus 0.58501**. This is a counterexample to extending the single-pair preference to a whole survey.

## What the likelihood counts

Let $m_i$ and $n_i$ be mean natural log depths relative to the log cutoff, divided by $0.40$. Let $d_i=m_i-n_i-h$, $a_i=\Phi(-m_i)$, $b_i=\Phi(-n_i-h)$, with $h$ the common rival shift. $\Phi$ and $\phi$ denote the standard normal distribution and density. The integral of the **unnormalized** positive-depth log ratio, including the chance of visiting, is

$$
Q(h)=\tfrac12\sum_i\{\phi(m_i)d_i+(1-a_i)d_i^2/2\}.
$$

Add the following contributions once per independent group. The constant factors for selecting the same visits cancel.

* If visits are logged, add $\tfrac12\sum_i a_i\log(a_i/b_i)$. The expected total is additive under any of the specified visit laws.
* If exactly one of two sites is visited, a detection identifies the visited site. Only a blank needs a correction, $U\log(U/W)$ with $U=(a_1+a_2)/2$ and $W=(b_1+b_2)/2$.
* If the whole group is visited or skipped, put $A=\prod_i a_i$ and $B=\prod_i b_i$. A blank has probabilities $U=(1+A)/2$ and $W=(1+B)/2$. Add

$$
U\log(U/W)+\tfrac12\sum_i (a_i-A)\log(a_i/b_i).
$$

The sum accounts for a visited site below threshold when another site reveals the visit. This includes exactly one detection. Singletons give independent visits. Equivalently, subtract $\{A\log(A/B)-(1+A)\log[(1+A)/(1+B)]\}/2$ from the logged result. This is the information lost when the two blank histories are combined.

For a pair, the true blank probability differs from the product of the marginal blank probabilities by $\pm(1-a_1)(1-a_2)/4$, positive for a shared visit and negative for exactly one visit. On bright inner rings a twelve-stop route may be blank with probability almost 1/2, while multiplying marginal blanks gives about $1/4096$. Near agreement with logged information under the **correct** likelihood can coexist with this large error in the probability of a blank.

## What a real survey must establish

Two public Hudson records illustrate distinct failures of these assumptions. These are source checks separate from the synthetic comparison.

* In the [Argentine preservation survey](../../../../../../data/audits/hudson-1991/argentina/README.md#january-2020-preservation-survey), H91-S06 and H91-S07 both showed ash in January 2020. Only S07 had a coherent layer. Neither supplies an individual depth. Even known visits and positive occurrences can leave the thickness table blank.
* In the [Chilean lake table](../../../../../../data/sources/hudson-1991/lake_core_measurements.csv), ignore empty rows, remove spaces from the IDs and separate the terminal `a` suffix. All four of 36 base IDs with four printed zeros have a same-day suffixed record. None of the other 32 does. See LS05, LLP03, LM01 and LM06 on lines 6–7, 11–12, 16–17 and 22–23. The [field audit](../../../../../../data/audits/hudson-1991/README.md#preservation-in-january-2020) supports missed recoveries. The pattern is consistent with recoring after an unsuccessful drive or with retrospective labels. It cannot establish the search rule. [Lawson, Cutler and Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [count check](../../../../../../tests/test_airfall_surveys.py).

Seek the planned roster, actual order, detection conditions, unresolved and negative attempts, and reasons for repeat visits. Neither example licenses fitting a blank as a zero or assigning a synthetic visit probability to a field site.

## Numerical checks and replay

[The plan](PLAN.md) preceded the main calculation. A second reader used the public inputs, enumerated visit and detection histories, integrated positive readings numerically and located candidate minima independently. The director saw some of these reference results after committing the plan and before completing the implementation. These are development checks. The inner-ring comparison and four-stop explanation followed inspection.

All rival probability factors outside $Q$ have nonpositive logs. Dropping the negative of those terms leaves a quadratic lower bound with leading coefficient $\sum_i(1-a_i)/4$. Search the interval where this bound is at most the zero-shift loss plus one. To bound the interior, the second derivative of the observed negative log likelihood is the number of potential readings $N$ minus the conditional variance of their complete Gaussian score, since the visit law is independent of the readings and shift. Taking the expectation preserves the upper curvature bound $N$. On an interval of width $w$ the smaller endpoint loss minus $Nw^2/8$ bounds the minimum from below. Bisect until the remaining possible gain is at most $2\times10^{-11}$ nats. This bounds the objective before rounding. The saved shifts are approximate and need not be unique.

With CPython 3.12.14 and [tested packages](../../../../../../requirements-tested.txt), the 144 independent fixed and minimized checks differed by less than $8\times10^{-12}$ nats. An informed second calculation subtracted blank-history losses and checked all 3,960 profiles, including local derivative refinements, within the same tolerance. The [tests](../../../../../../tests/test_volume_routes.py) retain a small independent enumeration and quadrature. Full independent scratch calculations are separate from the replay. The primary calculation took about 1.5 seconds in this environment. Using the fixed mean profiles avoided new simulations and fits.

~~~sh
python -m benchmarks.wrapped_angular.volume_routes
python -IS benchmarks/wrapped_angular/volume_routes_figure.py
python -m pytest -q tests/test_volume_routes.py
~~~

The default run checks the two 216-row summaries. Add `--out results/new-routes` to the first command with a fresh directory for all 3,960 individual scores and shifts. There are 3,168 planned configurations and 792 exploratory ones. For adjacent pairs the string after `s` gives the starting sector on each included ring, inside to outside. The first witness within $10^{-9}$ nats of each extreme is shown to avoid ranking roundoff. In [ranges.csv](ranges.csv) `above` and `below` count differences from independent visits beyond $10^{-7}$ nats. Blank columns give the smallest and largest signed differences from the marginal product over groups and assignments. Singleton controls have zero difference. In [gaps.csv](gaps.csv) `low` and `high` allow separate starts. The `same` columns and win, loss and tie counts compare common starts. Differences within $10^{-7}$ nats remain unresolved.
