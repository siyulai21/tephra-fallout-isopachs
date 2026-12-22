# Can a shared itinerary change which layout best distinguishes two deposits?

16 December 2026 UTC. Starting revision `a80a525e8fcfc8c8d650dc24cee9329d516aa64a`. We know the [independent-visit results](../effort/README.md), the [two-site example](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/paired-visits.md) and the [pair comparison theorem](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/visit-order.md). This is a new development calculation on exposed synthetic fields. There are no new errors, fitted packets, protected trials or real thickness observations. A second reader has the pair question and is checking the likelihood by a separate route.

## Keep the effort and evidence fixed

Use the [same inputs](../effort/PLAN.md#inputs-and-target) and their specified hashes, including the 576 ordered log depths. The layouts are 72437, 191411 and 333667. Truth 0 has volume 50 km³ and truth 1 about 121.31 km³. For each layout and truth use all eight rings, then separately just rings seven and eight. The [layout generator](../../../../../../benchmarks/wrapped_angular/calibration_design.py) at SHA-256 `e405cfba3d026ebbaddd79eb966370fc1b37ac112e11d3eacdbd8bfb3aa9f9d1` orders each ring by twelve consecutive angular sectors. Work from this ordering alone.

Before any readings each potential station has probability 1/2 of a visit. Potential log depths in centimetres have independent normal errors with standard deviation 0.40. Record exact depths reaching 0.2 cm. The analyst knows the roster, threshold, groups and visit law. All other entries are blank, even when an entire group has no detections. Compare these search rules, with independent random choices between groups.

- Use independent visits as the baseline. Also score complete visit logs under the same marginal effort. Logged visits include all non-detections.
- Pair adjacent sectors on every ring. Either start at sector 0 with 0–1, 2–3, … or start at 1 with 1–2, …, 11–0. Exhaust all 256 choices for eight rings and four choices for two rings. For each pairing either visit exactly one in each pair at random or visit both or neither with equal chances. Apply one rule to the entire layout.
- As secondary checks, visit or skip a whole ring, or visit or skip every station in one angular sector across the included rings. These are separate designs. Within each design flip an independent fair coin per group. The outer subset is its own experiment without information from inner visits.

The common budget is **expected station count**. The variance of that count and the cost of travel can differ. Never infer a route from thicknesses or use the best pairing as a forecast.

## What would change the decision?

Score expected log likelihood ratio in nats in favor of the truth. Larger means greater separation. Use the unshifted rival and then minimize over a single shift in rival log thickness for the **whole** mask, in units of 0.40. The primary comparison ranks layouts on all 96 stations with broad truth 1 after minimizing. Repeat every contrast in the reverse direction, at fixed scale and on the 24 outer sites.

For each rule retain the extrema across all permitted pairings, with a witness for each. Compare each pair of layouts at the same rule allowing their pairings to differ. Separately test using identical sector starts in both layouts. For each layout check if the independent score lies above, below or inside each range. Count a difference only beyond 1e-7 nats. Flag smaller differences as unresolved. A reversal relative to independent visits requires opposite resolved signs. A universal claim here requires checking the entire specified class. Do not extend the result to other routes or unrecorded search mechanisms.

## Checks before interpretation

Account for no detections and a single detection as well as multiple reports. Compare the probability of a blank group with the product of the marginal blank probabilities under the truth. Check by summing possible visit and detection histories on small examples, including a completely blank outcome, and test exact agreement of the fields and a common scale confound. Check against the archived `visits` and `sparse` controls in [surveys.csv](../effort/surveys.csv) (SHA-256 `8e71106165aa4bdd3a9a2f0e0552dc47991365a81f3522d0ff9d1422c5a1dc4a`). Recorded visits must bound the hidden-visit scores from above at fixed and adjusted scale.

Bound both tails of the shift search and check the global objective gap to 1e-9 nats before rounding. Do not rely on one stationary point or assume the extreme matching shifts bracket all minima. Require control and independent small-case discrepancies below 1e-8 nats. Preserve unresolved comparisons on failure. Keep the precision of the objective separate from the precision of its optimizing shift. Report how the answer depends on the recording process and what a field log would have to establish.
