# What changes when thin distal beds are harder to see?

Raising the detection threshold from 0.2 to 0.4 cm on the outermost ring left [ten comparisons unresolved](../replicates/). Using information from all 96 readings separates seven more. **The extension now has a strict advantage over every allowed repeat policy in 177 of 180 settings.** Three comparisons remain open. All ten are synthetic sensitivity tests. Their common layout and observation assumptions preclude interpreting this count as a field success rate.

The [registered supplement](../RESOLVE.md) keeps the upper bound for every adaptive allocation of 24 repeat visits to the first 72 positions. It includes even policies that see uncensored readings at all visits. For the extension, use the observed reports at all 96 distinct sites. A nondetection is an upper flag. Where the original comparison used only the outer two rings to bound the extension, the new calculation can also exploit evidence from the first six.

## A decision that respects the reporting rules

Sum the marginal log likelihood scores of the reported readings and ask whether the result favors the second field. Use the same simulated noise under both hypotheses. In each coordinate the score moves toward the second hypothesis. Rounding preserves order, and crossing the censor threshold also respects it because the likelihood ratio on a flag is the average likelihood ratio over the hidden interval. The decisions must therefore be nested, even under the spatially correlated law.

For a general coupling the probability of disagreement is an **upper** bound on variation distance between the coupled objects. Here nesting makes the disagreement probability equal the difference between the two probabilities of a specific binary event. That difference is a **lower** bound on total variation of the full reports. The marginal score need not equal the joint likelihood ratio.

There were 131,072 independent paired noise vectors in each case, with no reversed decisions. All ten one-sided lower limits hold together at 95% against simulation error under the stated laws. Under independent errors the additional deterministic likelihood-ratio calculation uses the original two grids and allows for rounding. None of the grid or nesting checks failed.

## Distances for the ten open comparisons

The first nine compare 50.00 and 31.25 km³. The last compares 50.00 and 80.78 km³. Distances refer to distinguishing those two known fields under each stated noise law. With equal prior odds a distance of 0.6 permits at best 80% correct decisions. Lengths in km indicate a spatial effect persisting across visits and accounting for half the variance. A dash indicates independent reading noise. The final extension lower bound uses the strongest of the previous, simulated and available deterministic bounds.

| Layout | Length | Log scatter | Paired lower | Extension lower | Any repeat upper | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 72437 | — | 0.3 | 0.73066 | 0.73549 | 0.58328 | Extend |
| 72437 | 300 | 0.3 | 0.45767 | 0.45767 | 0.38769 | Extend |
| 191411 | — | 0.3 | 0.60643 | 0.61212 | 0.62241 | Open |
| 191411 | — | 0.4 | 0.56363 | 0.56959 | 0.49188 | Extend |
| 191411 | 3 | 0.3 | 0.60782 | 0.60782 | 0.37712 | Extend |
| 191411 | 300 | 0.3 | 0.34916 | 0.34916 | 0.40213 | Open |
| 333667 | — | 0.3 | 0.66734 | 0.67111 | 0.61687 | Extend |
| 333667 | — | 0.4 | 0.59665 | 0.60034 | 0.48696 | Extend |
| 333667 | 300 | 0.3 | 0.37734 | 0.37734 | 0.39997 | Open |
| 333667 | — | 0.3 | 0.31546 | 0.31947 | 0.22902 | Extend |

## What would resolve the remaining cases?

* **Independent noise, layout 191411.** The rounded extension distance lies in [0.612117, 0.612306] rounded outward. A feasible policy placing all 24 repeats at site 65 gives [0.567155, 0.567370]. This policy chooses the site with the largest single-reading censored distance before rounding. The extension beats it, but the bound for all adaptive policies still allows 0.622412. Improving numerical precision on the extension alone cannot close that gap. A smaller upper bound would need to keep the loss of information below the detection threshold. A possible approach is to find an artificial censored Gaussian observation that dominates every one-site report in the sense of Blackwell. With independent noises, 24 fresh draws of such an observation could then simulate any adaptive sequence. The existence of a sufficiently informative yet tight comparison remains open.
* **Persistent noise over 300 km, layouts 191411 and 333667.** Even the empirical event differences, 0.35345 and 0.38171, lie below the repeat ceilings. Sharpening the simulation limits on that same event is unlikely to decide these cases. Joint decisions that use spatial covariance could give stronger extension lower bounds. A corresponding repeat bound would need to account for both censoring and the updated conditional distribution of each shared site effect after earlier reports.

The 24 likelihood grids agreed across resolutions. The largest mass discrepancy was below $1.6\times 10^{-13}$ and the largest single-site affinity discrepancy was below $9\times 10^{-16}$. The deterministic bounds and tolerances use ordinary floating-point arithmetic. The simulation limits concern the chosen event under the prescribed noise laws only. Neither calculation accounts for unknown deposit shape, observer behavior, preservation or access.

## Reproduce

[Decisions](decisions.csv) · [Block counts](blocks.csv) · [Grid brackets](brackets.csv) · [Hashes](receipt.json)

Use the [model snapshot](../../RUNS.md#model-snapshots). The [driver](../../../../../benchmarks/wrapped_angular/calibration_resolve.py) repeats all simulations and grids on verification. Cases and blocks are zero-based. Repeat rows are one-based. Empty fields mark comparisons without an independent-case grid.

~~~sh
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_resolve \
    --output "$study/identifiability/resolution" --verify
  python -m benchmarks.wrapped_angular.calibration_resolve --output "$work/resolution"
)
~~~
