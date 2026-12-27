# Sparse survey forecasts before fitting

[Survey evidence](README.md) · [Geographic checks](SPLIT-DESIGN.md) · [Implemented rule](../../../src/empirical_isopach/models/wrapped_angular/validation.py)

Adopted after inspecting the [geometry](SPLIT-DESIGN.md) and before fitting any Crater Peak result. This is a development study on three narrow sectors of a single volcano. A successful run here can demonstrate feasibility. It cannot independently validate the policy for other eruptions. The accepted deposits and [input digests](design/receipt.json) stay separate. The three reconstructions have no shared data, priors learned across episodes or thickness substitutions.

## Rules for this comparison

1. **Try the historical rule first.** Keep the same four geographic blocks, masks, buffering and auxiliary tests wherever the existing nested policy can be applied. For a fixed wrapped model using no inner tuning, allow the separately identified survey option `wrapped-outer-only-v1` only after all four nested settings fail. Other fits retain the existing error. Validation eligibility cannot change the full-survey likelihood, posterior, integration or mapping.
2. Take the median nearest-distinct-position distance in the model projection. For each of 1, ½, ¼ and 0 times this distance keep training rows *strictly farther* than the buffer from the held block. Group coincident geographic locations and enforce linked-site exclusions before counting. These three surveys contain no such links. Require at least four distinct non-collinear measured sites and six distinct positions with measurements or finite intervals in each of the four geographic training sets. Count neither lower limits fitted as points nor one-sided bounds. Do not double count coordinates. Do not count several linked descriptions as independent information. Keep every accepted row in the likelihood according to its recorded type.
3. Prefer the largest buffer for which every complement also has six measured readings. Only if none succeeds take the largest buffer satisfying step 2 alone. If none does, record failure. Report this second tier as **interval-assisted**. A wide interval may contribute little. Its two endpoints enter one joint event. The ratio and omission stresses in the [independent checks](SPLIT-DESIGN.md#independent-support-checks-for-the-proposed-fallback) illustrate fragility.
4. Fix the selected buffer for each quadrant and the distal quarter too. Label the support of each mask separately. Permit the second tier in an auxiliary test even if geographic prediction is possible using the first. Retain the actual memberships and failure reason for all unsupported masks. Record repeated masks. Never score an empty test or combine designs as independent replicates.
5. Report June's 12 stricter single-location predictions with a quarter-spacing buffer as a **separate** comparison. This is a different spatial target. Use exactly the memberships frozen in [the design table](design/masks.csv), and the same fitted observation law. For June, also show the dependence of support on counting the Finger Lake estimate and the Manley interval. Leave the registered four geographic folds intact. The most distant block has no point target.

## Anticipated outcomes and reporting

Geographic buffers should be about 5.5164, 3.6071 and 11.8172 km respectively. June depends on intervals. August and September meet the measured criterion. No quadrant passes the measured criterion. One June and two August quadrants have interval-assisted support. There is no September quadrant comparison. The distal holdouts repeat geographic block 3 exactly in June and August. Seven of eight distal tests overlap block 3 in September.

Archive memberships, numerical checks and predictions at each test row. Check the signed log-thickness errors (median prediction minus observation), absolute errors, observation interval coverage and log scores for measurements separately from event probabilities and log scores of the reported bounds. Retain numerical failures and warn where quantiles or mass outside the survey are poorly constrained. Show full-survey volume, limits on extrapolation and checks on observational choices separately from predictive skill. Do not select a method by volume agreement, held-out scores or visual appearance. Any new source or revised registration requires a separately labelled comparison retaining the fixed inputs above.

## Implementation and recovery

The [fixed plan](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d5d159381ebd1500c2bd736b3285d64f2fe19df6/data/audits/spurr-1992/FORECAST-PLAN.md) preceded these calculations. The proposed registry entries identify the special comparison explicitly. It applies only to nominated surveys after the ordinary rule fails. The report retains all failed nested settings, all tested outer settings, support counts and membership at the selected buffer. Its digest is part of the resume check. When a linked group has several surviving descriptions they contribute no independent sites to the eligibility count. Keep the linked rows in training together or remove the whole group when it intersects the test. No such group occurs here.

Run the following from a checkout. The first check verifies the archived partitions of previous fits and the new eligibility masks. The separate [single-location experiment](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/spurr_locations.py) uses the fixed June CSV directly. It checks each site and its geographic separation against the recorded masks before fitting. Restart in the same output directory with the same engine. A change of model or inputs needs a separate experiment.

```sh
python -m pytest -q tests/test_wrapped_sparse.py tests/test_spurr_locations.py
python -m benchmarks.wrapped_angular.spurr_locations --output results/spurr-1992/locations
```
