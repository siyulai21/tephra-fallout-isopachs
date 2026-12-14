# A second arithmetic stop in the concentration comparison

14 December 2026 UTC. Amendment to [the registered design](design.md) and [likelihood check](likelihood.md). Applies to the secondary discard witness only. Register before attempting the revised historical comparison.

## Reason for the stop

All 29 cached surveys and seven complete laws were available. The original combined report stopped at survey 6, Cordón Caulle 2011. The original binary64 running log sum admitted 2,431 of 3,480 complete-law transport classes and met its budget at rounded equality. A separate native sum exceeded the log budget by $7.10543\times10^{-15}$, or about $7\times10^{-18}$ in probability. The stored-law scan had positive slack. Preserve the failure and its original guard.

As a diagnostic only, summing exponentials of the **rounded class logs** with 70 digits, ignoring terms with logs at most −230, gave a complete-law excess of about $6.90\times10^{-18}$. Repeating that scan changed six memberships, first at zero-based rank 2,979. This is enough to reject a tolerance on the original comparison. Small mass differences need not imply small differences in expected volume. No survey-level conclusion was interpreted. Retain every computed input and the original order. Do not alter the budget or choose a set based on a downstream result.

## Arithmetic to use

For both stored and complete archives take each saved **normalized** binary64 log weight $w_i$ as an exact real number at the cache interface. No additional renormalization. For a finite weight the charge is

$$
c_i=\exp(\min(0,w_i+2/10^7)).
$$

The shift is exactly decimal, applied before rounding. A log weight of minus infinity carries zero charge. Reject NaN and positive infinity. This defines the design's adverse mass allowance for selection. It does not assert that the stored logarithm is an exact posterior weight.

Keep the unchanged nominal score and rank from the original implementation, independent of any proposed charges. Exclude zero-mass classes. Retain the original tie order for exactly equal represented scores, ascending native scale and then smallest native shape index after collapsing the isotropic aliases. Record those ranks and compare against the original scan. Use a single set of whole classes for both numerical settings as before.

1. Enclose each charge in integer multiples of $1/N$, $N=10^{60}$. Use the exact binary input ratio for clipping and shifting. At a clipped exponent of zero both numerators are $N$. At a finite exponent at most −160 use $[0,1]$ since $e^{8/3}>10$ by its first four Taylor terms. Otherwise evaluate the exactly shifted decimal exponent using correctly rounded Decimal exponential with 90 significant digits, take its two adjacent decimal neighbours outward, then floor the lower and ceil the upper after scaling by $N$. Intersect with $[0,N]$.
2. Independently enclose each interior charge by integer arithmetic. For clipped exponent $x$ set $r=-x/256\le5/8$. Use the alternating exponential sums through degrees 69 and 70 as lower and upper bounds for $e^{-r}$. Enclose each nonnegative term by integer floor and ceiling in units $2^{-320}$ using its predecessor times $r/j$. Add and subtract with directed endpoints. Square the resulting interval eight times, rounding outward after each squaring, then convert outward to units $1/N$. Check overlap with the decimal enclosure.
3. Sum the integer endpoints within each class. Independently for each arithmetic, starting with zero running totals, accept a class only if the trial upper is at most the exact integer $99999N/10^8$. Skip only if the trial lower is strictly greater. An exact equality belongs in the accepted set. Stop if an interval remains unresolved or the two scans differ at **any** trial. Record the charges, smallest certifiable distance to the budget and number of changes from the legacy binary64 proposal. Preserve the previous one-set decision rule for the complement and the $10^{-8}$ scientific margin.
4. Verify the aggregate mass in both original settings against the certified charge ceiling with the original absolute probability tolerance, without using that tolerance for admission. Keep the original log sums for mean and probability diagnostics. The adverse mean-ratio lower calculation must charge at least the certified upper mass of the selected set. Replay selection independently using the recorded class bounds. State which checks require the native cache.

Before replay test zero and clipped mass, the tiny branch, ordinary probabilities, exact and near ties on both sides, reordered equal scores, indeterminate intervals, overlap disagreement and a manufactured rounded overshoot. Recheck every proposed trial for every law. Report any unresolved comparisons or further stops. Numerical verifications condition on the original represented inputs, class order and arithmetic conventions. They do not certify upstream weights, true deposit behavior or invariance to re-encoding the posterior near a tie.
