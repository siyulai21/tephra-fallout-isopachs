# Can jointly fitted phase fields recover the whole fall from incomplete sections?

Reviewed 2026-12-15 UTC at `1e0506663a75a5dbf99e20ca11a9e3d68c47f699`.

> The sum can be identifiable while the phases remain uncertain. Test joint prediction of unseen sections using mixed stratigraphic resolution. If the field totals are ambiguous, test changing winds and incomplete coverage on known synthetic deposits.

## Evidence

The [Pinatubo check](../../../comparisons/phase-fields/pinatubo/README.md) at `7ddbb3ab705a50b291c406e3ff848805cfdb33cc` on 17 December 2026 UTC shows why model tests should include observations during an unfinished phase. A recorded thickness can cover every named unit yet miss later deposition. Vary this separately from omitting a phase or swapping two station identities. This field check does not revisit older fits.

The [field proposal](../../../comparisons/phase-fields/FIELD.md) at `832cab01df6ae3354708e09fcddd714e44f2740a` adds the Hōei comparison on 17 December 2026 UTC. Some [reported totals](../../../data/audits/fuji-hoei-revision/magill-review/whole-sequence.csv) are suspect. Use [phase evidence recovery](phase-evidence.md) to check the field interpretation. This addition does not revisit the other partial-exposure studies below.

On 17 December 2026 UTC the [phase comparison](../../../comparisons/phase-fields/README.md) at `ed1bfaa5b0d3d6f68c2fab421fe423ef44be1a21` tested the founder's proposal to infer cumulative thickness from a sum of latent phase fields. In a known two-shape family, separated partial readings and a distal total admit 0.5413–0.5838 km³. An additional proximal phase reading fixes the volume. A wrong phase label also gives a unique, biased answer. Allowing an unobserved proximal component removes the upper bound. This is a synthetic development result. No eruption fit changed.

[Observation convention](../../methods/reported-minimum-fitting.md) · [Four-law results](../../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) · [Matched rows](../../../comparisons/wrapped-angular-covariance/partial-exposure/overlap.csv) · [Davis stations](../../../data/audits/mount-st-helens-1980/cutler-review.csv) · [Pollena masking study](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md)

Treating a reported minimum as a fixed threshold raised median-map volumes by 16–25% in three reconstructed surveys. The geographic log score rose at all three. At Chaitén one block drove the gain, with a worse median at 72 of 77 measured sites in that block. On Mount St Helens two training sets exchange one trace station. At 51 identical withheld sites the mean log score gain swings from +0.204 to −1.822. The number of retained labels changes too.

At 37 complete Pollena sections, revealing the main sequence favoured a complementary fraction model over treating the visible depth as a threshold in all 12 comparisons. With the late ash revealed and 86 minima in training, all six comparisons favoured the threshold by section but the fraction model by spatial group. Eight Saviano profiles contribute one group. Hiding a known component cannot establish why another section is incomplete.

The [four training populations](../../../comparisons/wrapped-angular-covariance/partial-exposure/exchange/README.md) confirm a reversal on adding JD21 with or without JD1. Only the fits with JD21 favour threshold over point on log score. When adding JD1 after JD21, both log scores worsen. [Historical maps and sample IDs](../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) support some ash at both stations. They cannot validate the reported depths or explain the zeros in a later compilation. Preserve the positive reports and avoid inferring a detection threshold from predictive performance.

For `MSH-JD1` and `MSH-JD21`, check the [Davis tables](../../../data/audits/mount-st-helens-1980/reinspection/davis/), [archived inputs and plates](../../../data/sources/mount-st-helens-1980/), [Davis replay](../../../benchmarks/helens_davis.py), [plate reader](../../../benchmarks/helens_wood.py) and [exchange records](../../../comparisons/wrapped-angular-covariance/partial-exposure/exchange/) together. Keep the training intervention separate from rescoring a held target under the same predictions.

[Artificial instrument saturation](../../../comparisons/wrapped-angular-covariance/calibration/instrument/README.md) fixed a noisy reading limit at 100 cm. The follow-up was designed after inspecting the original synthetic comparison. Fitting the limit as an event improved volume in all twelve pairs against an exact point, yet 1 cm overlap fell in nine on the original two grids. [New grids](../../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/README.md) confirmed the average loss at 1 cm in all sixteen shifts. Seven cases took both signs between pairs of shifts. Pooling [across four levels](../../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/LOSS.md) reversed the gain in equally averaged overlap. These results depend on the stated censoring rule and error measure. A [spatial test](../../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/DISTANCE.md) preserved the 32 cm improvement in mean classification cost for every shared nondecreasing function of station distance between one and two times the base cost. A separate result for a single deposit need not follow the mean.

## Next test

Can phase information at **other sites** improve prediction of an entire deposit?

Compare jointly fitted latent phase-specific spatial fields with a total field times nonnegative phase fractions summing to one. Predict each reading at its own coordinates using the sum over the units it represents. Vary phase geometry, shared information, preservation and attribution. Keep unknown or missing layers distinct from zero. Assess identifiability of cumulative volume separately from the phase volumes. Compare cumulative isopachs, volume and uncertainty against known synthetic deposits, then compare predictions at complete withheld sections.

The [Fuji benchmark](../../../comparisons/phase-fields/FIELD.md#a-difficult-benchmark-at-fuji) offers independent phase fits, a cumulative-only model and borrowed distal thinning as comparisons. Distinguish an arithmetic subtotal from a second measurement. The 2015 estimates are masses, with no known true volume. A controlled test can mask distal phase labels while preserving verified totals.

Use the [field proposal](../../../comparisons/phase-fields/FIELD.md) to design a Pollena spatial test. Withhold all layers, totals and related readings at each target group. Compare phase sums to a single field respecting lower bounds, a complete training reference and the released convention. Include uncertain assignment and erosion. Freeze group membership, scores, decision criteria and numerical controls before fitting. The known Pollena profiles are development evidence. Independent validation needs fresh sections.

For the distinct preservation question, can paired partial and final collections establish what fraction was missing?

Seek known intervals of fallout from the same catch area. Record traceability to a station, collector geometry, exposure times, disturbance, units and any conversions. Check whether the total was itself inferred from the partial reading. A part and a total containing it have shared measurement error. Verify comparability before calculating a difference. If identifiable, compare the distribution of increments conditional on exposure time with assumptions behind treating every partial collection as a threshold. If no independent total is available, state which reporting mechanisms remain compatible.

## Decision

A total derived from the partial reading cannot calibrate its missing share. Require a separate measurement with comparable time and area support, and propagate shared error. In the earlier exchange study, a reversal under a single station exchange warrants a test of source identity and numerical screening. Preserve the primary field evidence even where the later compilation differs. Keep exposed components, eroded sections and externally fixed detection limits separate. Success on these development surveys alone cannot validate a common reporting mechanism. The [trials handover](trials.md) covers the completed [artificial grid experiment](https://github.com/siyulai21/tephra-fallout-isopachs/blob/65791515a3148ad4d25ac2ebab6773ec5580df87/comparisons/wrapped-angular-covariance/calibration/instrument/lattice/PLAN.md). For the reverse question in the [constituent study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/1a37aad281a9b7c69b27182871650302335166a4/comparisons/wrapped-angular-covariance/reverse-fractions/PROTOCOL.md), the sum is known and linked depths are withheld. Neither experiment calibrates natural preservation.

## Recovery

Run `python -m benchmarks.phase_fields` for all 28 cases in the [design](../../../comparisons/phase-fields/PLAN.md) and `python -m pytest -q tests/test_phase_fields.py` for rank, coverage and failure checks.

Run `python -IS benchmarks/wrapped_angular/partial_archive.py`, then `python -S -m benchmarks.wrapped_angular.partial_report`. Expect 116 verified fits, 29 baseline comparisons, 2,653 baseline predictions and eleven tables. These checks need no fitted-model installation. To recover an original calculation, use the [separate engine, study and input revisions](../../../comparisons/wrapped-angular-covariance/partial-exposure/RECOVERY.md). Keep the 328-site Chaitén edition distinct from the later coastal tests. Run `python -S -m benchmarks.wrapped_angular.partial_exchange_report` to check all 16 station fits and eight original controls.

For the trace sites use `python -m benchmarks.helens_davis` and `python -m pytest -q tests/test_helens_davis.py`. See [the field handover](helens.md#recovery) for a limited three-table replay with standard Python.
