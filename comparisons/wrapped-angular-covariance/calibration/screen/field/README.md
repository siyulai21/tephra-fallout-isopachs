# How much probability does the first screen miss on archived surveys?

**The product screen omitted more than 20 parts per million of the joint probability in three archived fits.** For Mazama it reported 9.97 ppm omitted, while the joint Gaussian calculation gives about 1,219 ppm, or 0.122%. The discrepancy is large relative to the screening target. Its effect on a specific reconstruction depends on which fields were removed.

The first screen chooses from 225,792 candidate components using their priors, the point readings and a product of probabilities for individual upper limits and thickness intervals. This audit keeps exactly that selection, then accounts for the dependence among those constraints after conditioning on the points. The [registered calculation](../FIELD.md) precedes expectation propagation, the second weight cutoff, importance correction and integration. It changes no eruption input, fit, map or published volume.

## Which surveys exceed the thresholds?

The [29-survey reference edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) contains 2,622 ordinary measurements, 597 reported minima fitted at their stated depth, 250 upper limits and 249 intervals. Twenty-two surveys retain at least one upper limit or interval. Seven have only point observations under this [minimum policy](../../../../../docs/methods/reported-minimum-fitting.md).

For the 22 surveys with bounded readings the ranges protect all the comparisons together at 95% against Monte Carlo error, conditional on the stated laws and numerical assumptions. Count a result as above or below a threshold only when the entire range lies on that side. The seven point-only controls use direct sums without simulation.

| Survey set | Threshold | Above | Below | Unresolved |
|---|---:|---:|---:|---:|
| Bounded readings | 10 ppm | 12 | 7 | 3 |
| Bounded readings | 20 ppm | 3 | 19 | 0 |
| Point-only controls | 10 ppm | 0 | 7 | 0 |
| Point-only controls | 20 ppm | 0 | 7 | 0 |

These thresholds correspond to the product selection target and the looser numerical check. The archived **product** losses all fall below 10 ppm. The following joint results show the three largest discrepancies and the three inconclusive comparisons at 10 ppm. Losses and limits are in ppm, rounded for display. The [complete table](summary.csv) records probabilities on a 0–1 scale.

| Survey | Upper limits | Intervals | Product loss | Joint estimate | Simultaneous range |
|---|---:|---:|---:|---:|---:|
| Mazama | 96 | 29 | 9.96650 | 1,219.19 | 1,191.42–1,247.61 |
| Laacher See | 8 | 53 | 9.99382 | 75.2377 | 73.7124–76.7982 |
| B-Tm | 13 | 28 | 9.99452 | 34.9214 | 34.5413–35.3057 |
| Aira | 23 | 2 | 9.99415 | 10.08286 | 9.98229–10.18448 |
| Tōya | 6 | 6 | 9.99840 | 10.00103 | 9.93550–10.06699 |
| Sakurajima Satsuma | 2 | 0 | 9.99700 | 9.99853 | 9.99611–10.00096 |

![Omitted probability under the product and joint event calculations, with selection counts under three rankings for all 22 bounded surveys](screening.png)

The three largest losses occur at distinct reported coordinates. They require no repeated observation as in the [one-coordinate exercise](../README.md#a-cluster-of-readings-at-one-position). The Campanian Ignimbrite survey has two locations with repeated coordinates. Its upper limit on omitted probability is 9.975 ppm. The number of constraints alone is also insufficient. Pinatubo has 57 and loses about 10.28 ppm, while Pirehueico has three and loses about 10.83 ppm. This comparison neither validates coordinate identities nor determines which reports are independent field evidence.

## Can we bound the omitted probability with a similar selection size?

The [envelope calculation](../TILT.md#proposal-and-upper-envelope) gives a deterministic upper bound on each joint event probability. Rank components by this upper bound times the point likelihood and prior. Stop when the remaining sum is at most 10 ppm of the simultaneous lower confidence limit on total joint evidence, subject to the original 96-component minimum. On the simultaneous coverage event, this ensures at most 10 ppm omitted by the new selection. The alternative [marginal rule](../PLAN.md#numerical-and-decision-checks) uses only individual event probabilities.

| Survey | Original product ranking | Envelope ranking | Marginal rule |
|---|---:|---:|---:|
| Mazama | 1,637 | 1,703 | 225,792 |
| Laacher See | 4,269 | 2,969 | 225,792 |
| B-Tm | 3,008 | 3,366 | 225,792 |
| Pirehueico | 49,850 | 50,337 | 225,792 |
| All 22 bounded surveys, sum | 195,768 | 195,576 | 4,124,608 |

The envelope ranking selects more components in 12 surveys, the same count in three and fewer in seven. Its largest proportional increase is 11.9% for B-Tm. The marginal rule requires all components in 18 of 22 surveys. Reranking can keep fewer candidates while recovering probability because the identities of the candidates change. The counts omit the cost of obtaining the envelopes and confidence limits. They do not establish a runtime gain or the accuracy of subsequent approximations.

If exact probabilities on the retained set were simply renormalized, the omitted probability would equal the total variation distance from the original joint law. It would bound changes in event probabilities. It cannot bound the change in an unbounded expectation such as mean volume. The [Pirehueico tail calculation](../../../enco-tilt/pirehueico.md) illustrates this distinction even near 10 ppm.

## Checks and limits

* All input digests, training rows, observation counts, effective continuation modes, proposal counts and first selection counts matched the archived fits. The largest absolute difference in product retention was below $8.3\times10^{-14}$. Askja, El Chichón, Minoan and Sakurajima An-ei used local-direction. The other 25 surveys used its crosswind-polar fallback.
* All five independent low-dimensional results fall within the new ranges. [Single-event and bivariate checks](../README.md#four-archived-surveys) give 0.881612 ppm for Askja, 9.991956 for Hudson, 9.746225 for Huilo and 9.998535 for Satsuma. The last settles the threshold comparison left open by simulation alone. The separate [trivariate calculation](../../../enco-tilt/pirehueico-subsets.csv) for Pirehueico gives 10.834281 ppm, with a probability enclosure of 9.948806–11.586097 ppm. The simulated range is 10.83077–10.83768 ppm.
* For each bounded survey draw one sample per independent probability bin in each of two strata, retained and omitted. There are 32,768 bins per stratum. All 1,441,792 ratios of importance weight to envelope fell below one. The maximum was 0.999999900000006. The smallest mean ratio within any stratum was 0.7088 at Laacher See, among selected components. These averages describe the tightness of the envelope. All sampled weights enter the calculation.
* The [binary Chernoff bounds](../TILT.md#estimation-and-checks) allow unequal bin means. The common penalty is $\log(2\cdot2\cdot22/0.05)$ for two tails, two strata and 22 surveys, separately from the earlier pilot. The result assumes independent uniforms and exact evaluation of the deterministic quantities. The implementation uses binary64, adds $10^{-7}$ to each log envelope and checks each sample. This is a numerical check, without directed-rounding guarantees. None of the ranges cover reporting assumptions, model error or future surveys.
* An [independent arithmetic check](../../../../../tests/test_calibration_archive_screen.py) recomputes the ratio means, inverts the divergence by a root solve on the log-odds scale and combines the two strata using odds. It agrees on every threshold decision. In the independent review the largest absolute differences were below $1.3\times10^{-14}$ in the stratum endpoints and $1.1\times10^{-18}$ in omitted probability.

## Replay

[All survey results](summary.csv) · [Draws, point-only ledgers and source records](archive.zip) · [Hashes](receipt.json)

Each bounded survey stores the zero-based component indices and log ratios in the production group order. Rows 0 and 1 denote retained and omitted components. Each point-only survey stores normalized total and omitted weights and selected counts by covariance group. The [driver](../../../../../benchmarks/wrapped_angular/calibration_archive_screen.py) replays the [pilot](../tilt/) and controls, verifies identities and recomputes the statistical decisions from archived draws. The quick check uses stored stratum totals. A fresh simulation reconstructs all component likelihoods, orderings and envelopes.

Use the source and survey folders under [Reproduce](../README.md#reproduce). The [figure](../../../../../benchmarks/wrapped_angular/calibration_archive_plot.py) reads only a verified release.

~~~sh
python -m benchmarks.wrapped_angular.calibration_archive_screen --verify --output "$pub/field"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_archive_screen \
    --root "$ref" --output "$root/results/calibration/field-screen-replay"
)
python -m benchmarks.wrapped_angular.calibration_archive_screen \
  --output "$root/results/calibration/field-screen-replay" \
  --bundle "$root/results/calibration/field-screen-package"
python -m benchmarks.wrapped_angular.calibration_archive_plot \
  "$root/results/calibration/field-screen-package"
~~~
