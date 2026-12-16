# What can a return after a failed recovery tell us?

**Keep the attempt number, the outcome of each search and the reason for returning.** If a second drive follows every failed first drive and only those failures, a labelled success tells us exactly which attempts took place. A final depth with the attempt number removed can lose all the evidence separating two possible deposits. Counting all the wholly blank pairs still leaves this ambiguity.

[Exact examples](#two-fields-can-leave-identical-final-records) · [Calculation](../../benchmarks/repeat_visits.py) · [Tests](../../tests/test_repeat_visits.py) · [Search decisions made in advance](visit-order.md)

## Two fields can leave identical final records

Consider two fixed pairs of sampling locations. At each pair always try the first location. Under **retry**, try the second exactly when the first misses. Under **planned**, decide independently with a fair coin whether to try the second. Each potential attempt yields a miss, a thin bed or a thick bed. Assume independent potential readings and independent pairs under each field. All coins are independent of one another and of the potential readings. These invented categories describe recoveries. A miss supplies no measured depth.

Compare reference field T to each of two rivals. The last two columns give the chance of a thick bed **given** a hit. Use the same search rule under both fields.

| Field | Pair | Hit at first | Hit if second attempted | Thick at first | Thick at second |
|---|---|---:|---:|---:|---:|
| T | Both | 1/2 | 1/2 | 1/4 | 3/4 |
| A | 1 | 2/5 | 7/12 | 5/12 | 5/12 |
| A | 2 | 3/5 | 3/8 | 5/12 | 5/12 |
| B | 1 | 2/5 | 3/4 | 9/20 | 9/20 |
| B | 2 | 3/5 | 1/8 | 9/20 | 9/20 |

Each design averages **three attempts** under every field. In T that is 1.5 per pair. Under either rival retry averages 1.6 then 1.4. The planned allocation stays at 1.5 each. These are expectations. The realized number of attempts, travel time and cost can differ.

Keep the pair identifier and record even an entirely blank pair. Compare three archives.

1. **Full** distinguishes unattempted locations, misses and both depths.
2. **Tagged** keeps every positive depth with its attempt number. The coin outcome and missed attempts are hidden.
3. **Last** keeps only the last positive depth without its attempt number. A later miss leaves an earlier hit in the record.

The score is the expected log likelihood ratio $D(T\Vert U)$ in nats for the whole roster against rival $U$. Higher means greater expected separation under T. Zero means the observable distributions coincide.

| Rival | Rule | Full | Tagged | Last |
|---|---|---:|---:|---:|
| A | Retry | 0.239287 | 0.239287 | **0** |
| A | Planned | 0.239287 | 0.232329 | 0.013577 |
| B | Retry | 0.498084 | 0.498084 | 0.060426 |
| B | Planned | 0.498084 | 0.434085 | **0** |

The zeros are exact. Check one pair by hand. In T, retry leaves a blank with probability $1/4$. A thick result comes from the first attempt with probability $1/8$ and the second with probability $3/16$. The three masses (blank, thin, thick) are $(4,7,5)/16$. In A each pair has the same blank chance and the same thick fraction $5/12$ among hits. No number of independent repeats of that final record distinguishes A from T.

Under planning, T instead gives $(12,11,9)/32$. A first hit survives only if no later hit replaces it. B matches this entire distribution at each pair. Merely changing the search rule in T changes the thick fraction among reported depths from $5/12$ to $9/20$.

## When retaining attempt numbers helps

Write $p$ for the first hit chance under T. Let $r_0,r_1$ be the probabilities of a second attempt after a miss and a hit. Set the planned probability **for each pair** to $c=(1-p)r_0+pr_1$ and keep it fixed under the rival. If the rival’s first hit chance is $p'$, the change in expected attempts there relative to planning is $(p-p')(r_0-r_1)$.

For full records the chain rule gives $D_1+cD_2$ under either design. Here $D_i$ compares the two potential outcome laws at attempt $i$. Given the first result the coin has the same law under both fields. Given a visit the second result is independent of the first.

With tags the first result is still known because the first attempt always occurs. Suppose second hits have probabilities $q,s$ under T and its rival, with conditional depth distributions $G,H$. For second attempt probability $z$, the observed contribution is

$$
F(z)=d(zq\Vert zs)+zqD(G\Vert H),\qquad
F''(z)=\frac{(q-s)^2}{(1-zq)(1-zs)^2},
$$

where $d$ compares Bernoulli laws. This follows by grouping second outcomes into no report, with mass $1-zq$, and reported depths, with masses $zqG$. For positive outcome probabilities the adaptive gain over planning is

$$
(1-p)F(r_0)+pF(r_1)-F(c)\ \ge\ 0.
$$

Convexity gives strict gain when $0<p<1$, $r_0\ne r_1$ and $q\ne s$. For deterministic retry the tags recover the full history. In general the last archive merges histories again. Under T the blank probability is $(1-p)(1-r_0q)$. If the first conditional depth law is $J$, the mass at depth $j$ is

$$
pJ_j(1-r_1q)+cqG_j.
$$

Use the rival's own expected visit probability in place of $c$ in this last formula for adaptive visits under the rival. For planning use $r_0=r_1=c$ throughout. Within a design, merging histories cannot increase separation. Across designs the table demonstrates both orders.

## Where the comparison fails

* **Matching only the total.** With one planned probability $\bar c$ for the roster, the full gain becomes $\sum_i(c_i-\bar c)D_{2i}$. Put the informative second measurement at the pair receiving fewer retries and even full records can favor planning. The tests exchange the informative pair at fixed total effort under both fields. The full and tagged gains each change from $+0.3\log(4)/8$ to its negative.
* **Dependence between attempts.** Suppose the first laws agree with a 50% hit rate. The second laws agree after a first miss but differ in hit rate after a first hit. Deterministic retry never sees that difference. Planning visits the informative branch with probability $1/4$, so even its tagged records discriminate. Shared preservation conditions can invalidate independence.
* **Uncertain field practice.** The [Hudson lake audit](../../data/audits/hudson-1991/README.md#preservation-in-january-2020) records four same-day pairs with a missed recovery and a suffixed drive. Dates and suffixes do not establish the order or the trigger. Seek a pre-survey roster, timestamps, recovery notes and the rule used to select reported depths. The examples establish no visit probabilities, thickness limits or changes to released volumes.

## Reproduce the comparison

~~~sh
python -IS benchmarks/repeat_visits.py
python -m pytest -q tests/test_repeat_visits.py tests/test_airfall_surveys.py
~~~

This is an analytical development example from 16 December 2026, starting at `626263d661819b859143dc4ce29a7a8c09817cd0`. The rivals were constructed to match one final archive each. The program enumerates histories with rational probabilities before taking logarithms. The tests check every final mass against the formula, the chain rule and both budgets. Treat numerical differences within $10^{-7}$ nat as unresolved unless the laws can be compared exactly.

A separate reader received the two-attempt question, archive definitions and tolerance without the proposed examples or prior results. The reader distinguished matching by pair from matching across the roster and supplied a check with $r_0=3/4,r_1=1/4$. Changing only the second depth mix kept the tagged gain at 0.00017756 nat but moved the last-depth gain from +0.00047089 to −0.01000702 nat. The tests reproduce both examples and the allocation reversal. The reader then independently reproduced all twelve entries in the score table. This checks the reasoning on invented laws. Independent field validation remains open.
