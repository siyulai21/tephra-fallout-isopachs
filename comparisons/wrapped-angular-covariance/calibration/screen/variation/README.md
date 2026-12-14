# Stored transport weights differ beyond the missing labels

Among the 22 surveys with bounds, **nine** show a discrepancy above 2.5 percentage points in the probabilities of transport families. Distinguishing angular power raises that count to **eleven**. Considering only families missing from the packet gave no transport lower bound above 2.5 points. Differences in the weights of *represented* families matter.

These are [total variation](../VARIATION.md) lower limits for the probability assigned to sets of model labels. A large difference on labels need not survive a finite measurement. The [single-location comparison](../marginals/) tests that separate question.

## What a label records

A transport family specifies a source scale and transported mean. Combine all indexed versions of the same isotropic mean. The finer division keeps the angular power in the regional covariance. There are 3,480 and 6,960 labels respectively. Neither division keeps the reading variance, archive covariance or regional amplitude. Sum *all* stored weights with the same label before normalizing. Multiple draws are allowed to share a label.

The 29 packet identities refer to archived bytes. A historical fit may have been produced by a different engine from the one in that archive edition. The complete comparison law uses the [occupancy calculation](../occupancy/) at the archived effective continuation. It is a model-law comparison with those packet weights.

For any set of labels compare its posterior probability under the complete joint likelihood with its probability in the stored approximation. The largest possible absolute difference is total variation. The exact maximizing set is unknown on bounded surveys. The calculation obtains a lower limit using the joint evidence in ten disjoint strata and label-specific upper bounds within each. It tries every subset of strata and, in each, chooses the labels that give the largest guaranteed difference. The [proof](../VARIATION.md) explains this optimization. It also shows why a missing-label probability alone can underestimate the discrepancy.

## Comparison across surveys

The table shows lower limits as percentages, rounded down, including all surveys whose finer limit exceeds 2.5%. The first column uses only the [previous missing transport event](../occupancy/). All three columns here allow for changing to a common stored geometry by subtracting each survey's [state variation limit](../geometry/bounds.csv) from its computed lower limit and taking the positive part. The [unrounded ledger](limits.csv) retains the comparison using the original reconstructed geometry.

| Survey | Absent transport | Transport | Transport and power |
|---|---:|---:|---:|
| Hudson 1991 | 1.91 | 6.15 | 8.59 |
| Sakurajima Bunmei | 2.33 | 5.91 | 8.13 |
| Pirehueico | 1.73 | 5.35 | 7.02 |
| Huilo | 1.47 | 4.94 | 6.55 |
| Sakurajima An’ei | 1.53 | 4.37 | 6.31 |
| Neltume | 0.66 | 4.41 | 6.13 |
| Sakurajima Satsuma | 0.38 | 3.50 | 5.01 |
| Taupo 232 | 1.26 | 3.18 | 3.99 |
| Kikai-Akahoya | 0.29 | 2.84 | 3.98 |
| Toya | 0.57 | 2.19 | 3.29 |
| Ilopango TBJ | 0.70 | 2.30 | 3.05 |

All 22 bounded surveys exceed 20 parts per million of probability at both resolutions. A lower limit below either threshold leaves that comparison open. Before subtracting the geometric allowance, selecting a subset improves on using all strata by more than $10^{-12}$ in two of the 44 bounded comparisons. These are Laacher See and Mazama at transport resolution. The recorded masks 528 and 784 index bits of the ten strata from zero. Masks can tie when strata are empty.

For the seven surveys with only point readings, a direct sum of Gaussian component evidences determines total variation up to numerical error. Enco alone exceeds 20 ppm, with 34.727 and 35.240 ppm at the two resolutions to the displayed precision. All seven are below 2.5%. These threshold comparisons are unchanged under the [common-geometry allowance](../geometry/README.md#which-events-can-use-these-limits) in either direction.

## Interpretation and checks

The same [simultaneous 95% event](../occupancy/README.md#numerical-evidence-and-uncertainty) over evidence strata covers both resolutions in all 22 bounded surveys. No additional random samples or independence between labels are needed. This guarantee assumes valid proposal envelopes, ideal sampling and exact arithmetic. The calculations use binary floating point. Every stratum log envelope total agrees with the previous reconstruction to within $3\times10^{-14}$. Reconstructing the witnessing probability difference from the chosen labels reproduces the reported limit to within $6\times10^{-16}$. The direct half-sum of absolute probability differences in the point controls agrees to within $8\times10^{-15}$.

At a common geometry, the [affine field argument](../FIELD-LAW.md) transfers each lower bound to total variation between laws of entire coherent, unrounded regional fields defined by the same model formulas. The finer separation uses absolute continuity of the complete coefficient law after conditioning, which here follows from positive observation noise. An event separating ideal fields may require exceedingly precise measurements. These results imply no minimum displacement of an isopach, thickness error, bias in a volume estimate or field validation failure.

## Inspect and reproduce

[Protocol](../VARIATION.md) · [Input identities](checks.csv) · [All 58 limits](limits.csv) · [Label probabilities and stratum envelopes](labels.zip) · [Checksums](receipt.json) · [Optimizer](../../../../../benchmarks/wrapped_angular/calibration_variation.py)

Use the locations in [the occupancy instructions](../occupancy/README.md#inspect-and-reproduce). The first command verifies the archived numerical results, including the previous study, and enumerates all 1,024 masks at each resolution. The following steps regenerate the stratum envelopes from the 29 historical surveys and posterior packets. The original computation reused the matching deterministic envelope arrays from the marginal comparison. Regenerating without that optional cache uses the same conditioning convention and does not repeat the random occupancy experiment.

~~~sh
python -m benchmarks.wrapped_angular.calibration_variation_report \
  --output "$pub/variation" --verify
work="$root/results/calibration/variation-replay"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_variation_archive \
    --root "$ref" --work "$work/records"
)
python -m benchmarks.wrapped_angular.calibration_variation_report \
  --output "$work/release" --bundle "$work/records"
python -m benchmarks.wrapped_angular.calibration_variation_report \
  --output "$work/release" --verify
python -m pytest -q tests/test_calibration_variation*.py
~~~
