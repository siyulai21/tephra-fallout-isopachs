# How much does the stored approximation change a local thickness probability?

**Less than one percentage point in all 1,015 comparisons**, under the simulation and numerical assumptions below. The largest upper limit was 0.844 points at Aira-Osumi. This is compatible with [much larger changes in the probabilities of transport families](../variation/). A probability for the thickness at one site can be almost the same under different transport shapes.

This is a comparison of two calculations within one model. It cannot validate either against a real deposit. It does not bound a volume error, an expectation, changes elsewhere on the map, or joint probabilities at several locations.

![Probability differences by location, survey type and threshold](probes.png)

The markers show the original estimates. Bars show the [amended limits](adjusted/summary.csv) for a common geometry and the stated arithmetic sensitivity. On point-only surveys the bars can be much smaller than the symbols. The 22 surveys with bounded readings also include simultaneous simulation limits. The groups contain different surveys. Their contrast cannot isolate the effect of censoring.

## What was compared

At each [probe](sites.csv) compare the probability of a regional thickness at or below a threshold under the complete mathematical posterior with that under the archived numerical approximation. The bed covariance enters conditioning. The quantity predicted excludes local bed fluctuations and fresh sensor errors.

The [archive edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) identifies the packet and observation bytes. Individual reports can record an older production engine. The [calculation snapshot](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab) evaluates the archived mixture and full likelihood using their effective continuation. It does not regenerate all historical fits.

* The nearest and farthest measurements use measurement class, distance to the vent and original row ID. Both were used in fitting. The vent is always retained.
* The angular gap uses the middle bearing of the largest gap between station directions and the median radius of the distinct stations away from the vent. The exterior probe uses that direction at twice the maximum station radius or halfway to the disk rim, whichever comes first. All report types enter both gap definitions. These sites need not be representative of unsampled terrain.
* At each site use 0.5, 2, 8 and 32 cm and the packet’s 2.5th, 50th and 97.5th percentiles. Use the actual saved thresholds throughout. Their forward probability residuals are below $1.3\times10^{-15}$, but a tiny residual need not establish an accurate inverse on a nearly flat part of a distribution.

The [design](../MARGINALS.md) fixed the locations, seven thresholds, scoring and sampling before the initial comparisons. Each survey gets one vote. No score treats stations or thresholds as independent eruptions.

## Results with the common geometry

Among the 770 comparisons on bounded surveys, the largest absolute difference in the initial estimates was 0.2994 percentage points at Toya’s exterior probe at the packet median. The largest upper limit, 0.84361 points rounded up, was at Aira-Osumi’s farthest measurement at the packet median. The greatest lower limit was 0.12188 points rounded down at the nearest Sakurajima Bunmei measurement, also at the packet median. The [signed limits](adjusted/thresholds.csv) there place the complete probability above the packet’s. Across the 22 surveys, 17 changes are positive, 11 negative and 742 unresolved.

A gap probe can differ from a sampled site. The [within-survey comparisons](adjusted/contrasts.csv) subtract the average absolute change at the two measurements from that in each gap. Averaging these contrasts over the 22 surveys leaves the sign open in all four comparisons.

| Gap | Thresholds | Mean contrast range in percentage points, rounded outwards |
|---|---|---:|
| Angular | Fixed thicknesses | −0.0825 to +0.1069 |
| Exterior | Fixed thicknesses | −0.0827 to +0.0701 |
| Angular | Packet quantiles | −0.1274 to +0.1287 |
| Exterior | Packet quantiles | −0.1228 to +0.1413 |

The 245 point-only comparisons give a maximum absolute upper limit below 0.001373 points, at Enco’s farthest measurement at 32 cm. There are 98 positive changes, 117 negative and 30 unresolved. All four gap contrasts are within 0.000052 percentage points of zero. Only the exterior gap at packet quantiles has a smaller mean discrepancy than the two measured sites.

The probability assigned by the complete law to the [central interval of the packet](adjusted/intervals.csv) uses opposite endpoints in the two threshold comparisons. For the 110 intervals on bounded surveys the resulting ranges all lie inside 94.59–95.40%. Only the Campanian exterior probe separates from 95%, with a range of 95.0138–95.3107%, rounded outwards. The 35 point-only cases lie just below 95%, by less than 0.00123 percentage points. These are probability masses under a fitted law. They do not measure coverage of true thicknesses.

## Why the original results needed two checks

**Geometry.** The initial calculation reconstructed the training geometry from the data, but used the stored training and probe basis for the cross-covariance. Six surveys have nonzero bounds on a possible basis change. Another ten differ in opposing variances alone. Even a small mismatch matters for what law a scalar probability represents. The [post hoc correction](../MARGINAL-GEOMETRY.md) transfers the original scalar results to a complete model using the stored geometry throughout. It bounds both the cross-covariance change and a [change in the posterior](../geometry/). The largest combined [allowance](adjusted/allowances.csv) is below 0.002631 percentage points at Shikotsu-1. Widening the limits does not produce a corrected point estimate.

**Probability limits.** Seven packet CDF values and three direct full sums exceeded one through numerical error, by at most $1.2\times10^{-14}$. The geometry-only comparison treats those ten entries as unresolved. For interpretation, the [numerical sensitivity](../MARGINAL-NUMERICS.md) allows each CDF or limit to vary independently by $10^{-10}$ and intersects the widened ranges with $[0,1]$. Only for plotting and descriptive centres are the initial values projected onto that range before subtraction. Relative to the unadjusted results, 30 point-only signs and seven bounded-survey signs become unresolved. All seven of the latter would have been negative. The [decision counts](adjusted/decisions.csv) preserve the initial and amended results. This tolerance is a sensitivity assumption without a proof of floating-point accuracy.

**Separate numerical replay.** For the six surveys with a possible basis change, repeat the calculation using one stored geometry at every step and the same randomized streams. All six selected exactly the same sequences of components. The largest absolute change in a CDF estimate was below $2.12\times10^{-13}$. Every repeated estimate lies inside the widened range from the initial study. All 210 pairs of ranges overlap. Direct completed-reading predictions and the triangular calculation agree within $1.31\times10^{-11}$ for conditional means in log cm and $2.87\times10^{-13}$ for variances. The [repeats](adjusted/repeats.csv) are dependent numerical checks. They neither replace the first estimates nor support any additional sign claim.

## Simulation and other controls

The [conditional Gaussian calculation](../../../../../benchmarks/wrapped_angular/calibration_marginal_gaussian.py) sums all 225,792 likelihood terms per point-only survey in floating point. Some tiny weights round to zero. Counts are retained in [the numerical checks](checks.csv). Applying the same two point-data selection rules as the packet reproduces its CDF within $3.45\times10^{-13}$. All direct changes remain below the corresponding omitted probability.

The [bounded-survey calculation](../../../../../benchmarks/wrapped_angular/calibration_marginal_sampling.py) uses two independent draws within each of 32,768 equal-probability bins per survey. Each draw uses the same completed readings for all five probes and all seven thresholds. There were no sampled weight-ratio underflows or violations of the event constraints. For Askja and Hudson a [one-event quadrature](quadrature.csv) agrees with the simulation limits. Doubling the integration order from 24 to 48 changed the probabilities by less than $6\times10^{-15}$ in both the original and [repeat calculations](adjusted/quadrature.csv).

The [paired inversion](../../../../../benchmarks/wrapped_angular/calibration_marginal_ratio.py) gives simultaneous 95% limits over all 770 bounded-survey CDFs under ideal independent sampling, valid proposal envelopes and exact arithmetic, conditional on the data, fixed packet, sites and thresholds. Independence across thresholds, sites or surveys is unnecessary. This event is separate from the [occupancy study](../occupancy/) and the [first-screen study](../field/). The dependent six-survey replay has a separate simultaneous 95% statement, hence at least 90% jointly with the first experiment by a union bound. Neither event accounts for misspecification of the underlying model.

## Reproduce

[Original thresholds](thresholds.csv) · [Original intervals](intervals.csv) · [Original role summaries](summary.csv) · [Original contrasts](contrasts.csv) · [Block sums](marginals.zip) · [Original checksums](receipt.json) · [Repeat estimates](adjusted/estimates.csv) · [Repeat block sums](adjusted/repeated.zip) · [Amendment checksums](adjusted/receipt.json)

Use the environment, original reference files, model snapshot and 29 packets from [the packet study](../occupancy/README.md#inspect-and-reproduce). The first commands verify the existing results, including the [independent decimal check](../../../../../tests/test_calibration_marginal_archive.py) of the amended tables. The [reader](../../../../../benchmarks/wrapped_angular/calibration_marginal_report.py) reconstructs the simultaneous limits from 128 blocks of 256 paired bins each. Digests identify the component draws, log ratios and conditional CDFs. Reconstructing these arrays requires the historical input data.

~~~sh
python -m benchmarks.wrapped_angular.calibration_marginal_report \
  --output "$pub/marginals" --verify
python -m benchmarks.wrapped_angular.calibration_marginal_update \
  --output "$pub/marginals/adjusted" --verify
python -m pytest -q tests/test_calibration_marginal*.py
~~~

For a fresh run use the [original driver](../../../../../benchmarks/wrapped_angular/calibration_marginals.py) and the [common-geometry driver](../../../../../benchmarks/wrapped_angular/calibration_marginal_repeat.py). The amendment intentionally uses the **published** first experiment as its reference, with the original receipt and threshold hashes pinned. It does not rebase itself on a newly generated first experiment. The optional cache holds only deterministic evidence envelopes for the separate variation comparison.

~~~sh
work="$root/results/calibration/marginal-replay"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_marginals \
    --root "$ref" --work "$work/records" --cache "$work/envelopes"
  python -m benchmarks.wrapped_angular.calibration_marginal_repeat \
    --root "$ref" --work "$work/repeat"
)
python -m benchmarks.wrapped_angular.calibration_marginal_report \
  --output "$work/release" --bundle "$work/records"
python -m benchmarks.wrapped_angular.calibration_marginal_report \
  --output "$work/release" --verify
python -m benchmarks.wrapped_angular.calibration_marginal_update \
  --output "$work/release/adjusted" --bundle "$work/repeat"
python -m benchmarks.wrapped_angular.calibration_marginal_update \
  --output "$work/release/adjusted" --verify
python -m benchmarks.wrapped_angular.calibration_marginal_plot \
  --output "$work/release"
~~~
