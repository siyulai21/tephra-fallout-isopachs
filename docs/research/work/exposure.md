# How much can an incomplete section tell us about the whole fall?

Reviewed 2026-12-14 UTC at `9b22b6cc7ec94a07eff2df50bd121516844d039d`.

## Evidence

[Observation convention](../../methods/reported-minimum-fitting.md) · [Four-law results](../../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) · [Matched rows](../../../comparisons/wrapped-angular-covariance/partial-exposure/overlap.csv) · [Davis stations](../../../data/audits/mount-st-helens-1980/cutler-review.csv) · [Pollena masking study](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md)

Treating a reported minimum as a fixed threshold raised median-map volumes by 16–25% in three reconstructed surveys. The geographic log score rose at all three. At Chaitén one block drove the gain, with a worse median at 72 of 77 measured sites in that block. On Mount St Helens two training sets exchange one trace station. At 51 identical withheld sites the mean log score gain swings from +0.204 to −1.822. The number of retained labels changes too.

At 37 complete Pollena sections, revealing the main sequence favoured a complementary fraction model over treating the visible depth as a threshold in all 12 comparisons. With the late ash revealed and 86 minima in training, all six comparisons favoured the threshold by section but the fraction model by spatial group. Eight Saviano profiles contribute one group. Hiding a known component cannot establish why another section is incomplete.

## Next test

Separate the influence of Davis stations JD1 and JD21 from the choice of reporting model on the same 51 Mount St Helens beds.

Use the [registered study](../STUDIES.md) for the four training populations. Check both original one-station controls before interpreting the fits with neither or both. Verify the original map and any sample IDs independently. An upper limit requires its own supporting evidence. If the fits are unavailable, look for a matched partial and final collection, record the duration, catch area and date, and check whether any total was itself inferred from the partial reading.

## Decision

A reversal under a single station exchange warrants a test of source identity and numerical screening. Preserve the primary field evidence even where the later compilation differs. Keep exposed components, eroded sections and externally fixed detection limits separate. Success on these development surveys alone cannot validate a common reporting mechanism.

## Recovery

Run `python -IS benchmarks/wrapped_angular/partial_archive.py`, then `python -S -m benchmarks.wrapped_angular.partial_report`. Expect 116 verified fits, 29 baseline comparisons, 2,653 baseline predictions and eleven tables. These checks need no fitted-model installation. To recover an original calculation, use the [separate engine, study and input revisions](../../../comparisons/wrapped-angular-covariance/partial-exposure/RECOVERY.md). Keep the 328-site Chaitén edition distinct from the later coastal tests. Check `tests/test_partial_exposure.py` and `tests/test_partial_report.py` in the tested environment.
