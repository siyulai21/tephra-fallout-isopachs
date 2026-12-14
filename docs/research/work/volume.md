# Does an independent volume prior suppress real broad deposits as well as impossible extremes?

Reviewed 2026-12-14 UTC at `a1ce7a59ad882cd9ac86af92f21c0752c0b6a719`.

## Evidence

[Replication and limits](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/README.md) · [Simulation intervals](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/intervals.csv) · [Recovery](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/RECOVERY.md) · [Independent-volume pilot](../../../comparisons/wrapped-angular-covariance/volume-prior/README.md) · [Shift theorem](../../../comparisons/wrapped-angular-covariance/volume-prior/ORDER.md) · [Two known deposits](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/README.md) · [Continuous probabilities](../../../comparisons/wrapped-angular-covariance/continuous-volume/README.md) · [Spatial interpolation](../../../comparisons/wrapped-angular-covariance/enco-interpolation/README.md) · [Marginal bounds](../../../comparisons/wrapped-angular-covariance/enco-rearrangement/README.md)

With its original amplitude law, Enco’s full model puts at least 0.241% of its mass above Earth volume. At 100 km³ the continuous upper bounds are now 7.22% for planar normalization and 4.49% for tapered advection, rounded up. Both still allow probabilities on either side of 2.5%. [Summing over disjoint regions](../../../comparisons/wrapped-angular-covariance/enco-sector-sums/README.md) puts the original probability above the tapered one at 100 km³. At 10,000 km³ it separates all three, with planar normalization in the middle. This conditional ordering does not establish a better model of the actual deposit. An independent prior reduces this defect in every continuous comparison at Enco. In the separate simulation, the original shape and reference prior still straddle a 2.5% probability above 100 km³. Seven upper percentiles remain unstable by the stream criterion. The large prior raises the median and reduces the upper quantile compared with the original amplitude law. Its numerical CDF crosses the original one. The exact shift theorem compares only priors that use the same likelihood for total volume.

## Next test

Measure how an independent volume prior changes the odds of a diffuse lobe that the survey barely samples.

Check for results of the [registered shape comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/abc78b486983fe4a6f8e7388fc970c6df4382186/comparisons/wrapped-angular-covariance/volume-prior/diffuse/PLAN.md) first. Use the public 50 and 121.31 km³ analytic fields as a development example. Hold the observed inner amplitude fixed, then allow it to vary under one declared common observation model. Compare the two shapes’ likelihoods and posterior odds under the same amplitude prior, then under the same independent volume prior. State the normalization, Jacobian, prior odds, reporting limit and sampling geometry. Test that rescaling a shape leaves the independent-volume answer unchanged. Independently integrate a low-dimensional case. Separate effects of missed area from those of a genuinely observed small deposit.

## Decision

If similarly supported fields get very different posterior weights, quantify how much of the difference comes from the prior. Check whether the extended survey discriminates the two. A result on exposed truth is a mechanism check. External validation requires a [separate protected challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md). Do not tune to or open the ongoing [calibration experiment](trials.md). Keep candidate and released fits separate.

## Recovery

Run `python -IS benchmarks/wrapped_angular/volume_records.py`. Expect 24 new streams, 27 models and 189 numerical intervals. Two models clear the threshold from above, 24 from below and one remains unresolved. Never extend or pool the fixed studies. For a short analytical alternative, run `python -IS benchmarks/wrapped_angular/volume_order.py --verify` and examine which changes to the observation process preserve a common likelihood. For a separate spatial check, inspect [the ordered probabilities](../../../comparisons/wrapped-angular-covariance/enco-interpolation/ordering.csv) and the registered disjoint-sector study before repeating a bound.
