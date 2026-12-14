# A detection limit raises the miss rate, yet distant stations still help

In three simulated surveys, recording everything below **2 mm** as an upper limit increased the probability of mistaking a broad deposit for a smaller one by **6.27–7.18 percentage points**. Those same surveys still identified the broad shape correctly more than two thirds of the time. Restricting coverage to the inner six rings reversed the balance. With the same reporting rule the broad shape was missed in 66.68–68.60% of surveys.

These statements concern a particular [two-shape experiment](PLAN.md). Every limit is reported, linked to its location and included in the likelihood. No finding implies that a collection of sites reporting only detected ash would have the same performance.

![Conditional probabilities of choosing the wrong shape for two survey sizes, three layouts and three reporting rules](reach.svg)

[What information comes from detections alone?](information/) Distant stations dominate at fixed scale, but a competing shape can fit them much better by changing its amplitude. The inner stations limit that adjustment.

## A mean log profile can give the wrong impression

Under the independent volume prior the [three mean log profiles](../README.md#what-a-reporting-threshold-can-hide) with the broader deposit true and all 96 sites observed gave posterior probabilities of only 32.09%, 40.27% and 40.61% for that deposit once the 2 mm rule was applied. All three choices therefore went against it. **The event of crossing a reporting limit depends on noise.** Both the set of sites with exact readings and the values retained there vary across surveys. Evaluating this decision once at zero noise does not average over either change.

The table uses new errors, the broad truth, 96 sites and the independent reference prior. Intervals include simultaneous simulation uncertainty. The final column counts individual paired decisions changed by the limit. Divide the first count minus the second by 65,536 to recover the signed difference before converting to percentage points.

| Layout | Error with all readings | Error with 2 mm limit [95% family limits] | Added error in percentage points [limits] | Correct → wrong / wrong → correct |
|---|---:|---:|---:|---:|
| 72437 | 20.08% | 27.26% [26.59, 27.95] | +7.18 [6.37, 7.99] | 7,724 / 3,017 |
| 191411 | 21.77% | 28.86% [28.17, 29.55] | +7.09 [6.26, 7.91] | 7,879 / 3,234 |
| 333667 | 25.52% | 31.79% [31.08, 32.50] | +6.27 [5.43, 7.11] | 7,726 / 3,616 |

All three lower limits for added error exceed zero. All three upper limits for error with a detection limit fall below 50%. The two [registered criteria](PLAN.md#comparisons-and-precision) resolve in different directions. This is a decision about shape. An inferred amplitude can move the fitted volume across 100 km³ even with the correct shape. No total-volume interval is being scored.

## Separate the effects of coverage, reporting and prior

The following results use the same layout order as the table. Positive signs always mean **more wrong choices** in the first condition named.

* **All 96 versus inner 72 under the 2 mm rule.** Adding the two outer rings changed the broad miss rate by −41.33, −38.86 and −34.89 points. Even the least favourable upper limit is −33.70 points. For the smaller truth the changes were −3.74, −3.37 and −1.86. On average the outer 24 sites yielded about 11.6–12.5 upper limits for the broad truth. The remaining exact values and the pattern of non-detections together were informative. The experiment cannot assign the improvement entirely to either.
* **Does the limit reduce the gain from broader coverage?** The [difference of the coverage effects](reach.csv) with versus without the limit was +1.82 [−0.45, 4.09], −0.28 [−2.58, 2.02] and +0.31 [−2.03, 2.65] points for the broad truth. All three intervals include zero. With the smaller deposit true, the corresponding +7.08, +8.00 and +6.31 points all have positive lower limits. Here the gain is detectably smaller.
* **Both limits versus the 2 mm rule alone.** Also treating readings above 1 m as lower limits at 1 m raised error on the full survey for both truths in every layout. The broad penalties were +1.74, +1.43 and +1.69 points. The smaller-truth penalties were +0.84, +0.66 and +0.63. This operation retains an event at the threshold. It differs from keeping a measured depth and describing it as a minimum.
* **Independent volume versus shared amplitude with 96 sites and the 2 mm rule.** The broad miss rate rose by +2.52, +2.60 and +3.09 points while the smaller deposit benefited by 2.23, 2.41 and 3.00 points. All six intervals exclude zero. The corresponding changes in [equal-truth average risk](averages.csv) were only about +0.14, +0.09 and +0.04 points. These descriptive differences do not establish a difference in average performance. The conditional trade-off is the more informative result.

## Scope and checks

Both physical fields share a compact lobe. Their diffuse scales of 1,250 and 2,500 km give integrals of 50 and 121.31137 km³. Each viewed as truth has fixed log amplitude zero. The fitted alternatives have equal prior odds. The oracle knows that amplitude. The two other rules integrate it with [the same reference mixture](../PLAN.md), anchored at the smaller volume for both shapes or independently at each shape’s own volume. Under any rule a positive log odds for the broader shape selects it. Truth 0 is smaller and truth 1 broader. The mask `uncensored` means **all 96 sites**, even with reporting limits. `truncated` means the inner 72.

We generated 65,536 independent standard Gaussian vectors for each layout, scaling to a natural log standard deviation of 0.40. The same vector was reused across truths, designs and rules in each comparison. With no pooling over layouts, 196,608 vectors produced 7,077,888 decisions. The limits are constructed from 504 two-sided exact binomial intervals with Bonferroni family error 0.05. [Paired switches](contrasts.csv) count disagreements in both directions. For differences subtract opposite endpoints. Every unresolved sign was allowed either outcome. The limits account for the finite simulation under this design. Real preservation, spatial correlation, geometry uncertainty, deposits outside this two-shape family and the effect of surveying only reported positives remain open.

All 36 analytic rates lay inside their [corresponding simulated intervals](risks.csv). Four signs were close enough to zero to flag, none in the primary contrasts. A second quadrature reproduced every nominal decision and every flag. See [how to verify the result](REPLAY.md) for exact paths, the two numerical checks and the raw decisions. No algorithm, release or prior changes on this evidence.
