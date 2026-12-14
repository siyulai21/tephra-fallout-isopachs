# What changes when neighboring and opposing bearings are considered together?

[Registered plan](design.md) · [Earlier vent study](../enco-vent/README.md) · [All 232 probability comparisons](unions.csv)

**Paired bearings settle 28 of the 32 previously unresolved comparisons with probability one half.** The question is whether the archived regional field thickens outward on **at least one of 16 rays**, with a separate stricter test for more than doubling. All 29 historical models, their stored Gaussian coefficient laws and the four distance contrasts are unchanged. The finite distances follow the authalic sphere from each model's reference vent.

![Probability bounds for any increase and more than doubling on 16 rays, with gray marginal intervals and colored pairwise intervals](unions.png)

## Half-probability decisions

Each count is a number of historical mixtures. The third column shows the ambiguity left by the earlier calculation. Adjacent bearings settle every new decision in this table. Adding opposing bearings improves some numerical bounds without resolving another comparison at one half.

| Distance in km | Event | Previously unresolved | Now below half | Now unresolved | Now above half |
|---|---|---:|---:|---:|---:|
| 0 to 0.1 | Increase | 7 | 19 | 0 | 10 |
| 0 to 1 | Increase | 7 | 19 | 2 | 8 |
| 1 to 3 | Increase | 11 | 19 | 2 | 8 |
| 3 to 10 | Increase | 6 | 22 | 0 | 7 |
| 0 to 0.1 | More than double | 0 | 29 | 0 | 0 |
| 0 to 1 | More than double | 0 | 29 | 0 | 0 |
| 1 to 3 | More than double | 0 | 29 | 0 | 0 |
| 3 to 10 | More than double | 1 | 28 | 0 | 1 |

For an increase from the vent to 1 km, the seven previously unresolved cases were the reason for this comparison. B-Tm, Ilopango TBJ, Laacher See, Mazama and Satsuma now have upper bounds below 0.35. **Enco** remains between 0.46435 and 0.50166, and **Tambora** between 0.45234 and 0.51735. At 1 to 3 km the two unresolved cases are Minoan at 0.49936 to 0.63687 and Tambora at 0.45131 to 0.59986. Enco moves above half at 1 to 3 km with bounds of 0.50761 to 0.57291.

The only model with probability above half of **more than doubling** on a tested contrast is Aira Ōsumi from 3 to 10 km, between 0.68845 and 0.68990. The previously unresolved doubling comparison in that distance range is Shikotsu 1, now between 0.24664 and 0.25018.

These are statements about the historical mixtures and the declared rays. At **every one of the seven** originally unresolved 1 km comparisons, the [nearest fitted station](../enco-vent/context.csv) is farther than 1 km from the reference vent. The nearest stations for Enco and Tambora are at 5.956 and 15.566 km respectively. The doubling contrasts at Aira Ōsumi and Shikotsu 1 span their nearest station radii of 4.181 and 9.930 km. The calculation cannot identify crater rims, physical near-vent maxima or erosion. A modeled increase does not establish an observed reversal in thinning.

## Where the gains come from

For **any increase**, median widths across the 29 mixtures fall sharply when the calculation can use adjacent bearings. The final column adds the eight opposing pairs. Width is the upper probability minus the lower probability.

| Distance in km | Marginal | Adjacent | All 24 pairs |
|---|---:|---:|---:|
| 0 to 0.1 | 0.14734 | 0.00055 | 0.00042 |
| 0 to 1 | 0.24071 | 0.00963 | 0.00963 |
| 1 to 3 | 0.28224 | 0.02513 | 0.02180 |
| 3 to 10 | 0.11876 | 0.00960 | 0.00603 |

Across all 232 comparisons, including doubling, widths exceed 0.1 in 84 marginal, 15 adjacent and 10 full calculations. The largest reduction from the original bounds occurs at Ilopango TBJ from 1 to 3 km, where the width for an increase falls from 0.83447 to 0.01664. Large residual uncertainty remains possible. At Youngest Toba Tuff from 3 to 10 km the final interval still spans about 0.284.

Opposing bearings reduce widths by more than 0.01 in 22 comparisons. In all 22 the improvement in the **lower** probability alone exceeds 0.01. On Aso 4 from 1 to 3 km the lower bound rises from about 0.6611 with adjacent pairs to 0.9425 with opposing pairs included. A pair can cover a much larger set of possible fields when the two rays can increase in different circumstances. In contrast, the largest improvement in the **upper** probability from adding opposing bearings is about 0.00929, on Minoan from 1 to 3 km. The adjacent ring already captures much of the relevant overlap.


## What the bounds use

For each positive stored component, calculate the 16 log thickness changes after subtracting the requested log factor. Conditional means include the same transport and coefficient means as the archived regional field. Covariance comes from differences of the two basis rows multiplied by one Cholesky factor. This preserves cross-covariance between radii and between bearings. A zero conditional deviation uses a strict deterministic comparison. Each component's lower and upper limits are combined using its actual stored weight.

The [registered derivation](design.md) uses 16 pairs of neighbors, including the seam, then eight opposing pairs. The best single pair union gives a lower bound on the 16-ray union. The first upper bound uses the 16 neighboring pairs after dropping the weakest edge, leaving a tree. The second uses a maximum-weight spanning tree from all 24 pairs, with weights equal to **lower** bounds on their intersections. If $k>0$ rays pass the threshold, at most $k-1$ tree edges can join passing rays. Taking expectations therefore gives an upper bound by subtracting the tree intersection limits from the sum of the single probabilities. Subtracting all 16 neighbor edges would fail when all rays pass. The tree and best pair are chosen within each component.

The [results](unions.csv) retain the original marginal, adjacent-only and 24-edge limits. Each decision is relative to 0.5 and keeps values within $10^{-8}$ unresolved. The intervals describe numerical bounds on a probability under each stated law. They have no nominal coverage level. The lower endpoint remains a lower bound over all azimuths since it uses a subset of bearings. The finite-ray upper endpoint need not hold between bearings. Exceeding the inner thickness by a factor greater than two is a different event from any increase.

## Numerical treatment

For each pair, choose the rarer outcome on each ray. Reversing one outcome changes the correlation sign. Recover the four cells of the joint distribution from the two marginal probabilities and one bivariate Gaussian probability. Evaluate nondegenerate cases with Owen's $T$, using half the squared norms of sums and differences of unit rows for the two correlation gaps. For a rare marginal below $10^{-12}$ keep the entire possible interval from zero to the smaller marginal for the rare intersection. This loses at most $10^{-12}$ in absolute probability per checked pair. Perfect alignment and perfect opposition use their analytic limits. Other bivariate values receive a $10^{-12}$ allowance in each direction, intersected with the marginal limits. This allowance is a numerical check without certified outward rounding.

The [pair implementation](../../../benchmarks/wrapped_angular/enco_vent_pairs.py) computes logarithms of both event and complement endpoints. Near zero thresholds it recovers the sum of the two distances from the half-probability point with the error function. Nearly equal aligned cutoffs can have indistinguishable ordinary CDFs. For such differences two positive Gauss–Legendre nodes integrate the normal density over the small interval. The branch uses width times one plus the larger absolute endpoint below $10^{-4}$. Its fourth-derivative remainder relative to the midpoint density is bounded by $10\exp(10^{-4})(10^{-4})^4/4320$ before rounding.

Kruskal's algorithm orders intersections using their log odds. On merging two trees let $r$ be the root with lower event probability, $i$ the joining vertex on that tree, and $j$ its neighbor on the other tree. Each tree is rooted at a highest-probability vertex. The merge adds

$$
(p_r-p_i)+(p_i-I^-_{ij})
$$

above the larger root. Both terms are nonnegative. Every eliminated root is charged exactly once, so the result equals the original tree sum. The final sum uses one common scale. An early synthetic stress test with standardized cutoffs around $10^5$ exposed several units of rounding error in the last place under repeated log additions. One unit near a log probability of $-5\times 10^9$ is already about $9.54\times10^{-7}$. The revised implementation also preserves positive discordance when two normal CDFs round to 0.5.

The table's complementary columns correspond to the **opposite** endpoints for the complementary event. For example, the complement of an upper union limit is a lower limit on no ray passing. A log lower bound of negative infinity can be vacuous. It alone cannot establish impossibility. The recorded clipping discrepancy is an upper bound shared across both tested factors in each processing block. The opposing-edge column counts components using at least one such edge, whether or not a tie admits another equally good tree. These counts carry no posterior weighting.

## Checks and replay

There were 252,189 positive component rows across the 29 stored packets. Repeating eight tests per row gave 2,017,512 component comparisons and 48,420,288 pair evaluations. The rare-tail rule substituted 21,141,355 intersections. At least one opposing pair entered the selected tree in 522,890 component comparisons. The largest raw Fréchet violation before clipping was at most $2.23\times10^{-16}$. The largest disagreement with the earlier marginal probabilities was below $3.67\times10^{-15}$. The largest absolute log discrepancy divided by one plus the absolute earlier log value was below $3.90\times10^{-15}$.

In 31 rows even the upper probability rounded to zero on the ordinary scale, with finite logarithms at both endpoints. The smallest recorded log upper was about $-1.45744\times10^8$ at Pinatubo layer C for more than doubling from the vent to 0.1 km. A zero width after rounding is inconclusive about the exact gap in such a tail. The Minoan increase from the vent to 0.1 km retained an upper bound of one, leaving a zero lower bound on the complement. The 29-packet finite-ray calculation used 188.82 CPU seconds including startup, with another 3.03 CPU seconds for plotting, on one numerical thread.

The [tests](../../../tests/test_enco_vent_pairs.py) include independent conditional-normal integration, degenerate correlations, aligned, opposed and independent rays, near-zero cutoffs, extreme tails, a separately constructed spanning tree and the exact angular probability for a two-dimensional standard Gaussian projected on the rays. The [receipt tests](../../../tests/test_enco_vent_pairs_study.py) check the historical mixture values, identities, probability order and complementary limits.

Restore the [29 historical inputs and packets](../enco-tail/reproduce.md#restore-the-frozen-evidence). Use one numerical thread and run from the repository root.

~~~sh
python -m benchmarks.wrapped_angular.enco_vent_pairs_study \
  --root "$old" --output "$out/vent-pairs"
python -m benchmarks.wrapped_angular.enco_vent_pairs_plot \
  --input "$out/vent-pairs" --output "$out/vent-pairs/unions.png"
python -m pytest -q tests/test_enco_vent_pairs.py tests/test_enco_vent_pairs_study.py
~~~

The study also writes survey checkpoints under the output directory. With unchanged input and code identities add `--resume` to reuse completed surveys.
