# What if two forecasts need opposite changes at the same station?

A station belongs to two tests. In one test the change to a new forecast looks better if the held depth increases. In the other it looks better if that same depth decreases. How many stations would have to change to erase **both** apparent losses, or to win both comparisons?

Keep all forecasters and sample memberships fixed. Count each changed station once, even in two samples. Compare the earlier and later mean absolute log error separately in each sample. An optional factor bounds every individual change. These are sensitivity calculations on positive point targets. They cannot establish that a transcription was wrong or that a field correction was plausible.

## Run the artificial cases

These files use standard Python 3.11 or later. The [solver](../../benchmarks/target_tradeoffs.py) takes `Pair` from [the original comparison](../../benchmarks/target_robustness.py).

~~~sh
python -IS benchmarks/target_tradeoffs.py
~~~

| Test | Earlier | Later | Held | Requirement on the revised depth for the later forecast to tie or win |
| --- | ---: | ---: | ---: | --- |
| First | 1 | 2 | 1 | At least √2 |
| Second | 2 | 1 | 1 | At most √2 |

There is exactly one acceptable depth. Both comparisons tie there. Neither forecast knot works. Even a dense finite grid of decimal depths will miss the solution. The program prints the squared multiplier 2, rules out both a strict win in each test and any solution using only rational depths, and checks 948 decisions by exhaustive enumeration.

The reverse error is possible too. Give the two earlier forecasts depth 1, with later forecasts 2 and 1/2 respectively. Each test can win on its own. The first now needs a depth at least √2 and the second needs at most 1/√2. No single depth works. Interpolating between the best pairs of **log gains** would create a fictitious solution. With two identical stations a solution exists by increasing one to 2 and reducing the other to 1/2. Neither station alone suffices.

One extra station can make rationality change the cost. In the first test alone add station b with earlier forecast 1, later forecast 25/16 and original depth 5/4. It is initially tied. Under a factor of two, changing only a to √2 still ties both tests. Editing b alone cannot overcome a's factor of 2 in the first test because b can reduce that product by at most a factor 25/16. Thus no single rational change suffices. Moving a to 6/5 and b to 25/16 gives products 8/9 and 18/25, two strict wins.

## Use with fixed predictions

From the repository root, with trusted code, use exact positive integers or `Fraction` for every depth and factor. Interpret `Pair` in the order earlier forecast, later forecast, held depth. Resolve identities first. Map a code to the same physical reading in the same units whenever it appears in both tests. A station may belong to just one test.

~~~python
from benchmarks.target_tradeoffs import Pair, minimum_edits, products

left = {"a": Pair(1, 2, 1)}
right = {"a": Pair(2, 1, 1)}
changes = minimum_edits(left, right, budget=1, factor=2)
assert changes == {"a": 2}
assert products(left, right, changes) == (1, 1)
assert minimum_edits(left, right, strict=True) is None
assert minimum_edits(left, right, rational_only=True) is None
~~~

- `None` means no solution under that budget and bound. An empty dictionary means the original scores meet the requirement. Each returned value is the **square** of the factor multiplying the original depth. Recheck the two products and the chosen stations. A product below one favours the later forecast.
- With `factor=B`, each depth can vary independently between its current value divided by B and its current value times B. Omitting the factor allows any positive depth. `budget` counts changed stations in the union. The program minimizes that count. It makes no claim about the uniqueness, likelihood or physical merit of the returned changes.
- By default each test must tie or win. `strict=True` requires two wins. `rational_only=True` requires each revised depth to be rational. Requiring two **exact** ties is a different feasibility problem because gains can be too large. The pruning used here would discard some such solutions.
- The retained alternatives can grow exponentially. The `limit` parameter bounds the number of states kept after each station. `OverflowError` means the search stopped without a decision. Temporary lists before pruning can be larger. No frontier is truncated to manufacture a negative result.
- Use [the earlier method](target-robustness.md) for one common multiplier or deletion. Neither replacement test models a shared conversion error across sites. For constrained sections, mixtures, weighted scores, multiple readings per station, a refit or a third comparison, revisit the assumptions before using these bounds.

## Why three numbers per option suffice

For positive forecasts `a` and `b` at a revised depth `d`, let `q` be the exponential of the later absolute log error minus the earlier one. Multiplying numerator and denominator by a common depth gives

~~~text
q(d) = exp(|log(b/d)| − |log(a/d)|)
     = a max(b²,d²) / (b max(a²,d²)).
~~~

The sign of the mean error change is the sign of the product of the q values minus one, separately for each test. Let A and B be the two original products. A gain at a site equals q at the original depth divided by q at the revised depth. Use gain one when a site is absent. For gains X and Y multiplied over all sites, the revised products are A/X and B/Y.

### One station

Split the allowed interval at all forecast knots from both tests. Without a cap it suffices to retain the closed interval from the smallest to the largest knot because both tails are constant. In either case always allow the original depth at zero cost. Keeping it as a separate option avoids splitting an opposing trade in two. Within each closed piece each gain is a constant times a power of the depth with exponent −2, 0 or 2.

If the gains move together or one is constant, a single endpoint is at least as good on each axis as every interior point. If they move against one another their product W is constant. Let U and V be the individual maxima on **that piece**. Then the first gain can be any value x from W/V through U, with second gain W/x. A fixed endpoint has W = UV. Either option can meet positive lower requirements r and s precisely when

~~~text
r ≤ U,    s ≤ V,    r s ≤ W.
~~~

A station may have several such options. Keep alternatives separate. A piece with both maxima at most one cannot improve on leaving the reading alone at lower cost. For the unedited reading use (1, 1, 1).

### Several stations

For a particular choice at each station, multiply U, V and W separately. The first gains have positive interval ranges and their products fill the entire interval from W/V to U. To construct a witness, start at each lower endpoint and distribute the required multiplicative increase over the stations in turn, using the full range at each until the desired product is reached. At most one station needs a value inside a piece. The second gain product is then exactly W divided by the first.

The weak test is the three inequalities with r = A and s = B. Its feasible first gains form the closed interval

~~~text
[max(A, W/V), min(U, W/B)].
~~~

For two strict wins require U > A, V > B and W > AB. On a nontrivial interval choose an interior point. A singleton can still give two strict wins when it comes from a fixed pair whose two coordinates already exceed the requirements.

The program walks through stations, grouping choices by number of changes. It updates larger counts first so that each station can be selected only once. At equal count and stage one triple can replace another if it is at least as large in **all three coordinates**. Multiplication by the same positive future options preserves that order. The algorithm keeps one representative of each undominated triple. Some redundant triples may survive. This has no effect on the decision. A feasible count k ends the search at that and higher counts, since leaving all later sites unchanged is feasible. Smaller counts continue.

For a faster impossibility check, bound each coordinate by itself. For each station find the largest value of that coordinate over its options, including one for no change. Multiply the k largest station values. If even this bound falls short with budget k, the decision is negative. Never use the three independent bounds as a joint witness.

A special case needs only sorting. Suppose every station with a useful edit has one option with W = 1 and U and V at least one. This happens, for example, when the two pairs swap the same forecasts. Every combined first-gain interval includes one. If the unchanged scores do not suffice and the product constraint permits a solution, only one side needs to grow. Sort stations by U when A is at least one and by V otherwise. The first k entries give the furthest attainable endpoint on the needed side at cost at most k. Their opposite endpoint already reaches one. Scan these prefixes to the first feasible count. If a nonsquare forced tie precludes rational corrections, larger prefixes with W = 1 cannot fix it.

For a general step with m candidates, sort in decreasing order by U, V and W. Rank V by binary search. A Fenwick tree of prefix maxima tells whether an earlier candidate has both V and W at least as large. This needs O(m log m) comparisons per step. The number of alternatives and the bit lengths of the fractions are separate costs.

### Why rational arithmetic works

Every endpoint is rational. Its gains are rational squares because the constant a/b cancels when dividing q at two depths. Thus each U, V and W, and their products, are rational squares. A chosen rational first gain can be obtained using rational squared depths. The original score formula can check those squares directly.

For rational **depths**, the first gain itself must be a rational square. On an interval with positive length, find a rational square strictly inside. For endpoints L and H choose a positive integer D greater than `2 max(1,H)/(H−L)`. Then the first multiple of 1/D above √L is below √H. Its numerator can be found by integer square root. Squaring gives the desired gain. Distribute the increase as before. All whole factors and the last partial factor are rational squares. Each replacement depth is rational.

If the feasible interval is a singleton, test its numerator and denominator for perfect squares. A nonsquare singleton cannot occur at W/V or U. It therefore requires W = AB with A nonsquare. Any coordinatewise smaller triple either fails the ordinary inequalities or also forces the first gain to be A. This proves that dominance pruning remains valid under the rational restriction.

## An independent finite check

The example program checks two-station problems with forecasts that are integer powers of two relative to each original depth. It includes missing comparisons at a station, constant predictions, opposite directions and bounds of 1, 2 and 4. The independent calculation sums differences of absolute distances directly on a grid of quarter powers of two. It never uses gain products or the pruning routine.

For these examples the grid is exhaustive. Express the first gain in base-two log units. Each endpoint gain has an even integer log, and the log thresholds are integers. A weak feasible interval therefore has integer endpoints in log units. A nondegenerate interval contains a half-integer strictly inside. On a trade, half a gain step requires only a quarter step in log depth. A strict solution at a singleton uses knot values. For rational depths, any weak solution without a strict one must use a singleton. Its log is an integer and it is a rational square precisely when the integer is even. Whole log-depth steps then suffice. This explains the separate integer and strict minima in the grid check. There is no claim that a fixed grid is exhaustive for arbitrary inputs.

The [tests](../../tests/test_target_tradeoffs.py) also exercise a rational interval of width 10⁻⁷⁵, unit changes, repeated alternatives, missing stations, and the earlier aligned-direction solver. The results concern invented forecasts. A new study needs a frozen station crosswalk, a physically justified bound and an explicit account of shared errors before interpreting the count.

## Why a search limit matters

For rational input in binary notation, deciding whether at most k changes suffice is NP-complete. The statement holds for ties or wins, two strict wins, rational or real depths, no cap or **any fixed rational cap greater than one**. There is no claim that every instance needs a long search. The following argument concerns these exact decisions, with no minimum margin imposed.

**A certificate is short.** For each changed station specify its squared multiplier. The construction above uses products of input fractions raised to bounded powers, a constant number of further rational operations on those products and at most one interior choice. The bit lengths of the products and of the grid denominator D are polynomial in the total input length. For a rational-depth restriction also check perfect squares. The verifier can recompute both products and the selected count in polynomial time.

**A station can encode a choice.** Let C > 1 denote the cap. Give each station original depth 1 with both earlier forecasts 1. Give station i the two later forecasts sᵢ and 1/sᵢ, with 1 < sᵢ ≤ C. Its first gain is one below depth 1 and increases to sᵢ² at sᵢ. The second gain is one above depth 1 and increases to sᵢ² at 1/sᵢ. The best options are (sᵢ², 1) and (1, sᵢ²). Put S = ∏sᵢ. Both thresholds equal S while the product of the gains is at most S². With the full edit budget, two ties or wins require both gains to equal S. This happens exactly when the factors can be split into two groups of equal product. Rational depths suffice. For independent factors the explicit frontier has 2ⁿ distinct points.

**Reduce exact cover by 3-sets.** Start with the usual NP-complete problem of covering m = 3q elements exactly once with a selection of n triples. Use a nonempty universe. If m > 3n or an element never occurs, output a fixed negative instance, for example the single station above with s = (1+C)/2. Otherwise give the m elements multiplicatively independent rational labels hᵢ > 1 and add another such label H. For each triple let uⱼ be the product of its labels. Let R = ∏uⱼ and V = ∏hᵢ over the m elements. Use these n+2 factors as the sᵢ values.

~~~text
u₁, …, uₙ, H V, H R/V
~~~

Every element occurs, so all are nonempty products of labels. The total is H²R². Each half must have product HR and exactly one H. The triples on the side containing HR/V must multiply to V, precisely an exact cover. Conversely, an exact cover gives two equal products.

To keep the labels short and the factors within the cap, put L = 3n+1, P = (m+1)! ⌈LC/(C−1)⌉, and use `(Pi+1)/(Pi)` for i from 1 through m+1, with the last label H. Every i divides P. Each numerator is coprime to all denominators. A common divisor of two numerators divides P times the index difference and is coprime to P. The difference divides P, so the divisor must be one. This proves multiplicative independence. Each factor contains at most L labels, hence is at most `(1+1/P)^L ≤ 1/(1−L/P) ≤ C` by the binomial and geometric series. Bit lengths are polynomial. For unbounded depths use the same construction with C = 2. The gains are constant beyond their knots.

**Strict wins.** Let M be the product of the numerators of the original factors in lowest terms. At extreme choices the two score products are reciprocals, with numerator and denominator at most M before cancellation. Without a partition one is at least 1+1/M. Every interior choice is weakly worse on both axes than some extreme combination, so the same lower bound on the worse score applies.

Set r = 1+1/(8M), c = r² and d = r. Append two stations with the same original depth and perfect earlier forecasts, and respective pairs of later forecasts (c, 1/d) and (d, 1/c). Here cd = r³ < 1+1/M < C. The first inequality follows by expansion and the second from any original factor p/q having p/q−1 ≥ 1/q > 1/M. If a partition exists, taking the two new depths c and 1/c multiplies each tied score by d/c < 1. Without a partition, the two new stations together can multiply either score by no less than 1/(cd), insufficient for a strict win on both.

Multiplying all inputs by their common denominator preserves every ratio. The same difficulty therefore occurs with integer inputs, a common held depth, and two perfect earlier forecasts. A cap of one allows no change. Practical studies may be far easier than this worst case.
