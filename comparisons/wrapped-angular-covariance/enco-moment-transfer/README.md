# A volume-specific limit narrows the Enco uncertainty

The original Enco model gives a probability **between 1.991% and 3.595%** of more than 10,000 km³ of regional fallout. The earlier ceiling was 4.358%. The new limit uses the expected volume within each model component. The range still straddles 2.5%, leaving the 97.5th percentile unresolved at this threshold. It stays above 100 and at most one million km³.

At Huilo the original model assigns **at most 15.88 parts per million** to volumes above one million km³, down from 32.60 parts per million. Yet its modeled mean exceeds 26,121 km³. These calculations illustrate extreme sensitivity to rarely realized fields. They do not establish plausible physical eruption volumes.

## What was compared

[Design](design.md) · [Earlier probability limits](../enco-overlap/README.md) · [Final decisions](decisions.csv) · [Methods](methods.csv) · [Prices](prices.csv)

We kept all 225,792 native labels per survey, combining covariance settings and mean shapes in the historical geometry. Each model conditions on the same reports. $P$ denotes the original crosswind-polar model, $Q$ planar normalization. Neither comparison uses the final stored subset in place of the full law. $V$ integrates the regional field over the whole Earth, excluding local bed and measurement errors.

The [normalized model's earlier calculation](../enco-overlap/means.csv) bounded a positive volume integral at each label using 2,112 vertices. For bounded readings, its numerator drops the event and its denominator includes it. Their ratio gives a conditional mean ceiling $U_i$. We first applied Markov’s inequality at each label, then asked what additional constraint follows from the common Gaussian intercept.

After all readings are completed and all other coefficients are fixed, the intercept contributes a Gaussian residual with standard deviation $\sigma$ on the log-volume scale. Thus $V=W\exp(\sigma Z-\sigma^2/2)$ with $W\ge0$ independent of a standard normal $Z$ and $E[W]\le U_i$. The [registered derivation](design.md) uses the least concave majorant of

$$
g_\sigma(x)=\Phi((\log x-\sigma^2/2)/\sigma).
$$

Evaluate that majorant at $U_i/T$ to bound the conditional probability of exceeding $T$. The curve itself is convex at sufficiently small positive $x$, where substituting the mean directly can give a false ceiling. A [two-point mixing control](joins.csv) exhibits this failure. For each finite positive argument and $\sigma>0$, the exact majorant improves strictly on Markov. Its limiting form at $\sigma=0$ is Markov’s bound. Numerical equality is possible when a probability rounds to one.

We applied the [common-coordinate Gaussian comparison](../enco-overlap/design.md) to transfer these conditional limits from $Q$ to $P$, with each label’s own posterior weight. A second calculation adds the available aggregate $Q$ probability ceiling as a constraint. It keeps four nonnegative multipliers, called prices in the tables. Each supplies a valid upper bound. A search missing the best multiplier would give up precision.

## Enco at 10,000 km³

The table shows nominal ceilings in percent, rounded upward. The direct calculations use each conditional cap separately. The last column also uses the smaller of the aggregate ceiling, the overall Markov bound under $Q$ and the direct $Q$ ceiling.

| Constraint | Direct $Q$ | Direct $P$ | Constrained $P$ |
|---|---:|---:|---:|
| Aggregate alone | 100 | 100 | 4.35743 |
| Conditional Markov | 0.82476 | 3.91663 | 3.76296 |
| Gaussian intercept | 0.67849 | 3.60736 | 3.59400 |

The full-posterior Markov ceiling at $Q$ is 31.165% from a [mean ceiling](means.csv) of 3,116.49 km³. Even the much smaller 0.67849% from the conditional calculation leaves the earlier [spatial limit](../enco-interpolation/decisions.csv) of 0.66334% as the stronger constraint on $Q$. The main improvement under $P$ comes from the restriction within labels. A single aggregate probability budget permits spending too much on labels where the volume integral itself rarely exceeds the threshold.

## Limits at all four thresholds

These are upper limits in **parts per million**, rounded outward over both the nominal and adverse calculations. The original Enco model's earlier ceilings in this table use the earlier probabilities as external inputs with an absolute allowance of $10^{-8}$. The earlier [repricing experiment](../enco-overlap/sensitivity.csv) separately changed the budget passed to its own multipliers. All four new Enco limits below use the new conditional calculation under the adverse inputs as well.

| Survey | Threshold in km³ | Earlier $P$ | Best $P$ | Best $Q$ |
|---|---:|---:|---:|---:|
| Enco | 100 | 119,108.30 | 115,229.16 | 72,117.11 |
| Enco | 10,000 | 43,574.23 | 35,940.01 | 6,633.35 |
| Enco | 1,000,000 | 19,059.10 | 18,120.40 | 321.99 |
| Enco | Earth volume | 13,004.55 | 12,118.34 | 0.01008 |
| Huilo | 100 | 9,551.88 | 9,551.88 | 9,686.87 |
| Huilo | 10,000 | 50.11 | 50.11 | 51.16 |
| Huilo | 1,000,000 | 32.60 | 15.88 | 11.13 |
| Huilo | Earth volume | 10.34 | 0.428 | 0.01002 |

At Huilo the table uses the registered finer partition with 256 cells. The 64-cell calculation gives 15.89 and 11.14 parts per million respectively at one million km³. No percentile decision changes between partitions. Neither comparison orders the two Huilo probabilities from upper limits alone. For extremely rare events the absolute sensitivity allowance can dominate the calculation. For example, the nominal Huilo limit for $Q$ above Earth volume is about $1.07\times10^{-11}$ in probability. Adding $10^{-8}$ largely determines its displayed upper limit.

**Post hoc implication for Huilo.** Repeating the [earlier tail calculation](../enco-convex-events/README.md) with these finer bounds gives

$$
E_P[\min(V,10^6)]\le100+9900(0.009552)+990000(0.00005011)<245\ {\rm km}^3.
$$

Together with the [earlier full-law mean floor](../enco-huilo/populations.csv) this forces positive probability $p=P(V>10^6)$ and

$$
E_P[V\mid V>10^6]>10^6+(26{,}121-245)/(15.88\times10^{-6})
>1.63\times10^9\ {\rm km}^3.
$$

The identity uses $E[V\,1_{\{V>T\}}]=E[V]-E[\min(V,T)]+T\,P(V>T)$. It assumes the same full mathematical posterior in both calculations. It gives no claim about a median map, the stored slots or an observed deposit.

## Controls and limitations

[Source hashes](sources.csv) · [Surveys](surveys.csv) · [Covariance groups](groups.csv) · [Budget tests](budgets.csv) · [Two-patch fields](fields.csv)

* The 512 covariance groups gave conditional log-amplitude standard deviations from 0.0462 to 0.9712. Independent observation- and coefficient-space variance calculations differed by at most $1.20\times10^{-14}$. Each survey’s unnormalized evidence arrays and displacements matched the previous calculation by SHA-256.
* The first manufactured near-tie control failed the $10^{-8}$ accuracy criterion. At displacement $10^{-14}$, equal masses and budget 0.61, replacing an ill-conditioned difference by its entire positive term gave a ceiling too high by $9.30\times10^{-8}$. Before the historical calculation we added a second elementary bound. For $0\le x\le h$, $pG_d(x)-a x\le(p-a)_+h+p\,\mathrm{erf}(d/\sqrt8)$ since $G_d(x)-x$ attains its maximum at $\Phi(-d/2)$. We retained the smaller upper and also reported the original fallback in the columns named `unrefined` and `p_unrefined`. The near-tie discrepancy fell below $10^{-15}$. None of the 216 positive-price historical rows invoked either fallback. All historical decisions agree without the adjustment.
* All 72 tangency examples, nine budget tests and four manufactured fields passed. The two-patch calculations integrate a two-variable Gaussian field first in one order and then the other. Their largest absolute discrepancy was below $2.56\times10^{-15}$. An additional 648 checks used the independent noise-space standard deviations, a separate root solver, ordinary normal tails and extended-precision summation. The maximum probability discrepancy was below $1.59\times10^{-11}$, and the final decisions agreed.
* Between 8,362 and 39,760 conditional Gaussian limits per comparison rounded to one. At prices with extremely small posterior masses, the computation sets aside an explicit upper allowance of $\exp(-700)$ per omitted term before summation. All labels enter the evidence. These safeguards and the [adverse input changes](design.md) are numerical sensitivity checks without directed-rounding certification.

## Reproduce

Run the [overlap study](../enco-overlap/README.md), preserving the blocks under `$out/overlap/blocks`. The [residual study](../enco-residual/README.md) provides a second ledger of the earlier numerical sources and likelihood arrays. Use the same restoration, numerical environment, repository root and single-thread settings. The output directory must be empty. The calculation took about 49 seconds of CPU time after the previous blocks were available.

~~~sh
python -m benchmarks.wrapped_angular.enco_moment_study \
  --root "$old" --previous "$out/overlap" --output "$out/moment"
python -m pytest -q tests/test_enco_moment_data.py tests/test_enco_moment_transfer.py \
  tests/test_enco_moment_caps_study.py
~~~

The public tables are independently testable without regenerating the intermediate blocks. The compressed block hashes include elapsed CPU metadata. Compare the numerical array digests separately on a fresh run.
