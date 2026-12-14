# Does an independent volume prior suppress real broad deposits as well as impossible extremes?

Reviewed 2026-12-14 UTC at `66a2cd77b545baf8058c310ba6f861f05f267cab`.

## Evidence

[Replication and limits](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/README.md) · [Simulation intervals](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/intervals.csv) · [Recovery](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/RECOVERY.md) · [Independent-volume pilot](../../../comparisons/wrapped-angular-covariance/volume-prior/README.md) · [Shift theorem](../../../comparisons/wrapped-angular-covariance/volume-prior/ORDER.md) · [Two known deposits](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/README.md) · [Continuous probabilities](../../../comparisons/wrapped-angular-covariance/continuous-volume/README.md) · [Spatial interpolation](../../../comparisons/wrapped-angular-covariance/enco-interpolation/README.md) · [Marginal bounds](../../../comparisons/wrapped-angular-covariance/enco-rearrangement/README.md)

With its original amplitude law, Enco’s full model puts at least 0.241% of its mass above Earth volume. At 100 km³ the continuous upper bounds are now 7.22% for planar normalization and 4.49% for tapered advection, rounded up. Both still allow probabilities on either side of 2.5%. [Summing over disjoint regions](../../../comparisons/wrapped-angular-covariance/enco-sector-sums/README.md) puts the original probability above the tapered one at 100 km³. At 10,000 km³ it separates all three, with planar normalization in the middle. This conditional ordering does not establish a better model of the actual deposit. An independent prior reduces this defect in every continuous comparison at Enco. In the separate simulation, the original shape and reference prior still straddle a 2.5% probability above 100 km³. Seven upper percentiles remain unstable by the stream criterion. The large prior raises the median and reduces the upper quantile compared with the original amplitude law. Its numerical CDF crosses the original one. The exact shift theorem compares only priors that use the same likelihood for total volume.

In a [paired synthetic comparison](../../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/README.md) the reference independent-volume prior raised the risk of missing a 121.31 km³ diffuse shape by 15.91–18.03 percentage points on six inner rings and 1.69–2.32 on eight. It favoured the smaller truth. Moving the prior centres higher reversed the trade-off. Reporting only bounds below 0.2 cm also reversed the preferred shape on all three broad mean log profiles. A fixed profile does not give the frequency of that reversal.

## Next test

Check how often a model with the correct reporting law misses the broad lobe after censoring.

Follow the [paired reporting study](../../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/PLAN.md). Check for completed batches and code revisions first. Use the fixed new streams and layouts, keep all non-detections and compare both possible truths under the same readings. Require both the continuous likelihood check and simultaneous bounds on the matched errors. For a short independent task, verify the [full-vector reconstruction](../../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/review/README.md) or the periodic Gaussian error bound before interpreting the study.

## Decision

If similarly supported fields get very different posterior weights, quantify how much of the difference comes from the prior. Check whether the extended survey discriminates the two. A result on exposed truth is a mechanism check. External validation requires a [separate protected challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md). Do not tune to or open the ongoing [calibration experiment](trials.md). Keep candidate and released fits separate.

## Recovery

Run `python -IS benchmarks/wrapped_angular/volume_diffuse_figure.py` for the 216 paired contrasts. Run `python -IS benchmarks/wrapped_angular/volume_records.py`. Expect 24 new streams, 27 models and 189 numerical intervals. Two models clear the threshold from above, 24 from below and one remains unresolved. Never extend or pool the fixed studies. For a short analytical alternative, run `python -IS benchmarks/wrapped_angular/volume_order.py --verify` and examine which changes to the observation process preserve a common likelihood. For a separate spatial check, inspect [the ordered probabilities](../../../comparisons/wrapped-angular-covariance/enco-interpolation/ordering.csv) and the registered disjoint-sector study before repeating a bound.
