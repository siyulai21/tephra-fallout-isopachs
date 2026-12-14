# How much can an incomplete section tell us about the whole fall?

Reviewed 2026-12-14 UTC at `898c7a39d7ce29c06bd403db2d92abb02cfd7f9e`.

## Evidence

[Observation convention](../../methods/reported-minimum-fitting.md) · [Four-law results](../../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) · [Matched rows](../../../comparisons/wrapped-angular-covariance/partial-exposure/overlap.csv) · [Davis stations](../../../data/audits/mount-st-helens-1980/cutler-review.csv) · [Pollena masking study](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md)

Treating a reported minimum as a fixed threshold raised median-map volumes by 16–25% in three reconstructed surveys. The geographic log score rose at all three. At Chaitén one block drove the gain, with a worse median at 72 of 77 measured sites in that block. On Mount St Helens two training sets exchange one trace station. At 51 identical withheld sites the mean log score gain swings from +0.204 to −1.822. The number of retained labels changes too.

At 37 complete Pollena sections, revealing the main sequence favoured a complementary fraction model over treating the visible depth as a threshold in all 12 comparisons. With the late ash revealed and 86 minima in training, all six comparisons favoured the threshold by section but the fraction model by spatial group. Eight Saviano profiles contribute one group. Hiding a known component cannot establish why another section is incomplete.

The [four training populations](../../../comparisons/wrapped-angular-covariance/partial-exposure/exchange/README.md) confirm a reversal on adding JD21 with or without JD1. Only the fits with JD21 favour threshold over point on log score. When adding JD1 after JD21, both log scores worsen. [Historical maps and sample IDs](../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) support some ash at both stations. They cannot validate the reported depths or explain the zeros in a later compilation. Preserve the positive reports and avoid inferring a detection threshold from predictive performance.

[The synthetic study](../../../comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md) fixes the reporting process. The paired test is shared with the [trials topic](trials.md). Keep one set of calculations and verify the [specific experimental inputs](../../../comparisons/wrapped-angular-covariance/calibration/instrument/RECOVERY.md) before using it.

## Next test

Test the reporting likelihood where the missing information is known, using the fixed 100 cm ceiling in the synthetic surveys.

Use the [registered design](../../../comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md) for true instrument saturation. Verify release of the original trials separately and require exact masks before reading any fit. Keep each model's predictions apart from the field tests. In parallel seek matched partial and final collections, recording duration, catch area and date. Check whether any total was itself inferred from the partial reading.

## Decision

A reversal under a single station exchange warrants a test of source identity and numerical screening. Preserve the primary field evidence even where the later compilation differs. Keep exposed components, eroded sections and externally fixed detection limits separate. Success on these development surveys alone cannot validate a common reporting mechanism.

## Recovery

Run `python -IS benchmarks/wrapped_angular/partial_archive.py`, then `python -S -m benchmarks.wrapped_angular.partial_report`. Expect 116 verified fits, 29 baseline comparisons, 2,653 baseline predictions and eleven tables. These checks need no fitted-model installation. To recover an original calculation, use the [separate engine, study and input revisions](../../../comparisons/wrapped-angular-covariance/partial-exposure/RECOVERY.md). Keep the 328-site Chaitén edition distinct from the later coastal tests. Run `python -S -m benchmarks.wrapped_angular.partial_exchange_report` to check all 16 station fits and eight original controls.
