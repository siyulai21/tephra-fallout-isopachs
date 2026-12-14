# How much of the joint posterior has no representative in a stored fit?

**In 11 of 22 surveys with bounded readings, the archived fit assigned no weight to full components carrying more than 2.5% of the complete posterior probability.** Combining components that share a regional prior leaves seven such surveys. Combining further by transport leaves none. The estimates concern the particular archived fits. They measure missing probability in the model's discrete component list, without measuring changes in bulk volume or at a single location.

Consider Hudson 1991. The [first screen](../field/) omitted about 10 parts per million (ppm). All 10,958 selected components passed the next weight cutoff. The 8,192 stored positive entries represented only **2,495 distinct components**. Together the unrepresented components carried 10.874–10.897% of the complete posterior probability. Repeated components can represent different completed readings or coefficient distributions. Simply deleting repeats would discard that information.

![Missing probabilities for 22 surveys with bounded readings and seven with points only. The largest differences between first selection and stored labels occur among the bounded surveys.](absent.png)

The [numerical limits](losses.csv) are often closer together than the width of a marker. The dashed lines show 20 ppm and 2.5%.

## Which labels exceed each threshold?

Use the registered [three label definitions](../OCCUPANCY.md#estimand) on the [29 historical surveys](../../RUNS.md). The numbers below count surveys whose lower limits exceed the indicated probability. Every upper limit for the remaining surveys was below the threshold. The 95% limits for the 22 bounded surveys are simultaneous under the assumptions below. The other seven surveys permit direct Gaussian sums.

| Set of labels inspected | Bounded, above 20 ppm | Point only, above 20 ppm | Bounded, above 2.5% | Point only, above 2.5% |
|---|---:|---:|---:|---:|
| Full components after the first screen | 3 | 0 | 0 | 0 |
| Full components stored | 22 | 3 | 11 | 0 |
| Regional priors stored | 22 | 0 | 7 | 0 |
| Transport labels stored | 22 | 0 | 0 | 0 |

The largest missing transport probability was 2.332–2.347% at Sakurajima Bunmei. Its missing full-component probability was 7.988–8.033%. At the other extreme, Askja stored eleven distinct components, missing only 0.0197–0.0198% of full probability. A count alone gives no general measure of accuracy.

For the seven point-only packets, the extra loss is entirely a consequence of the second cutoff. Missing full-component mass was 50.74 ppm at Enco, 24.54 ppm at El Chichón and 20.0048 ppm at Tambora. The last comparison is extremely close to the descriptive threshold. All seven missed less than 10 ppm after grouping by regional prior.

### Would more distinct labels help?

At Pirehueico even a hypothetical optimal set of 8,192 labels must omit at least 0.866% of the posterior probability under the computed capacity bound. The packet actually used 1,969 distinct labels. At that count **any** set must omit at least 7.20%, and the particular set omitted 10.732–10.756%. At Hudson the corresponding 8,192-label bound is zero. Reducing the count to the actual 2,495 raises the bound to 6.99%. A zero lower bound leaves the minimum unresolved. These bounds do not decide how to allocate the available draws. Replacing repeated samples with a larger number of distinct labels can also change the approximation to the conditional reading distribution.

## Independent checks

All 29 component assignments were unique. No two distinct noise and archive combinations within a design met the covariance-indistinguishability tolerance. The largest covariance difference to a matched label was below $1.8\times10^{-14}$. All order checks passed, and all seven direct point calculations recovered the archived selection and cutoff. The sorted point weights agreed within $5.56\times 10^{-15}$. All 1,261,568 fresh simulation ratios were bounded by one, with no observed underflow. Every first-screen range overlapped the separate [first-stage study](../field/), and each of its five low-dimensional reference values fell in the new range. Pirehueico's [independent trivariate calculation](../../../enco-tilt/pirehueico.md) agreed on the assignments and omitted probability within the stated numerical comparisons.

Three extra [checks after registration](../../../../../tests/test_calibration_occupancy_archive.py) keep the same sets of labels.

* The [Huilo and Satsuma reconstruction](../../../enco-huilo/) recovers the same identities in all 8,192 positions at both surveys. The independent order-128 bivariate quadratures fall within the simulation limits. The absolute differences from the new estimates are below 0.211 ppm.
* A regional label ordinarily covers 16 full components. An isotropic one covers 48 because its three dilution indices represent the same mean. The corresponding counts for transport are 64 and 192. The implied counts of isotropic labels from the [stratum sizes](strata.csv) are consistent at both resolutions on every survey. The seven point-only packets attain the best possible retained probability at their counts in the direct numerical comparison, as expected from ranking the point likelihoods with their priors.
* The evidence calculation rebuilds geometry from training coordinates. The [geometry audit](../geometry/) bounds changes in any fixed set's probability when the **complete model** instead uses the stored geometry. Subtracting the matching state limit from each lower endpoint and adding it to each upper endpoint leaves every comparison in the three **stored** rows of the table unchanged. This check holds the archived labels fixed. It says nothing about which labels would be selected by a new fit.

With a [common geometry](../FIELD-LAW.md), missing transport mass also gives a lower bound on total variation between laws for an **entire coherent field** in exact arithmetic. The [finite-evaluation result](../PROBES.md) and [sharp counts](../PROBE-COUNT.md) explain why this is possible and why even small observation noise matters. The claim for transport uses a disjointness property that fails for the finer label sets. Measuring the entire coherent field, with no error or rounding, is an idealized experiment.

## What these probabilities measure

For a full label retain the source scale, amplitude, angular power, noise level, local covariance and complete transport shape. For a regional prior drop the noise and local covariance labels and combine the identical isotropic means. For a transport label also drop amplitude and angular power. Each coarser label is present if any of its full components has positive stored weight.

The first selection uses a product of marginal event probabilities. For surveys with bounds, this happens before the model approximates the joint event likelihood. A second weight filter precedes storage or sampling. A point-only fit stores all components retained through both filters. With bounds, the model instead samples two scrambled Sobol populations of 4,096 completed readings apiece. A component can be absent even if it passed both filters. Duplicated entries still represent one distinct full label. These results depend on the actual scrambles and sample sizes. They cannot predict how many labels a different sample would miss.

The probability missing from the stored full labels bounds total variation from below for the full discrete mixture index. A single thickness prediction may be much less sensitive. Nearby covariance labels can generate almost indistinguishable fields. Conversely a low-probability component can dominate an expectation of an unbounded quantity. See the [continuous expectation calculation at Pirehueico](../../../enco-tilt/pirehueico.md) for an example. Neither 20 parts per million nor 2.5% implies a particular change in a volume quantile.

## Numerical evidence and uncertainty

* The [assignment search](../../../../../benchmarks/wrapped_angular/calibration_occupancy_match.py) retains all compatible increasing group assignments within each design. Labels with the same covariance can remain ambiguous. The intersection and union of possible positive labels give opposite probability endpoints. The coarser label sets are present directly in the archived mixture.
* For the seven point controls the calculation sums the Gaussian likelihoods in floating point. For the 22 bounded surveys the joint event probabilities use independent samples within [prespecified component strata](../OCCUPANCY.md#joint-evidence-and-simultaneous-simulation-control). A bounded-variable Chernoff inversion gives the displayed simultaneous 95% limits under ideal independent randomization, valid proposal bounds and exact arithmetic. The event includes all label resolutions and capacity checks here. It is separate from the [earlier first-selection study](../field/).
* The analytical probability inequalities hold in real arithmetic. Actual sums, Gaussian conditioning and simulated ratios use binary arithmetic. Univariate Normal probabilities, fixed bivariate and trivariate quadratures and analytic enclosures are separate controls. Agreement with quadrature cannot by itself certify an inequality or a simulation error probability. The simulation limits exclude uncertainty in the underlying geological model.
* A best-case count bound uses the sum of the largest evidence upper bounds available at the given number of slots. On point surveys the component evidences are known and the best-case loss is exact up to numerical rounding. On bounded surveys the count bound can be zero even when **this particular** sample misses substantial probability.

## Inspect and reproduce

[Checks and packet identities](checks.csv) · [Missing probabilities](losses.csv) · [Stratum evidence](strata.csv) · [Replay archive](packets.zip) · [Checksums](receipt.json)

The [reader](../../../../../benchmarks/wrapped_angular/calibration_occupancy_report.py) uses each likelihood stratum's component memberships, evidence envelope fraction and fresh simulation records. It also repeats the label intersection and union, assignment ordering constraints, identity hash construction and probability decisions. The [generator](../../../../../benchmarks/wrapped_angular/calibration_occupancy.py) reconstructs the original covariances, first screen, proposal order and joint likelihood envelopes. The original portable posteriors contain the stored mixture weights. Never use an illustration bank or later volume draw archive in their place.

The [screen replay](../README.md#reproduce) defines the environment, root, reference and model locations. Use the same extracted historical surveys, reports, partitions and holdout files. Add the 29 archived posterior files, about 349 MB, to that reference directory. The verification command alone uses the published numerical record without reloading the model packets.

~~~sh
python -m benchmarks.wrapped_angular.calibration_occupancy_report --verify --output "$pub/occupancy"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- \
  'eruptions/*/results/wrapped-angular-covariance/posterior.npz' | tar -xf - -C "$ref"
work="$root/results/calibration/label-replay"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_occupancy \
    --root "$ref" --work "$work/records"
)
python -m benchmarks.wrapped_angular.calibration_occupancy_report \
  --output "$work/release" --bundle "$work/records"
python -m benchmarks.wrapped_angular.calibration_occupancy_report \
  --output "$work/release" --verify
python -m benchmarks.wrapped_angular.calibration_occupancy_plot --output "$work/release"
~~~

To resume after interruption rerun the generator with the original work directory. It verifies previous record and archive hashes before continuing. Use a fresh directory when the reference edition, archived inputs or numerical implementation changes.
