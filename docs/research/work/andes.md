# Which southern Andean observations constrain primary airfall?

Reviewed 2026-12-14 UTC at `3dfbd1bd744440b3208fd7c26dc38f08c62b968f`.

## Evidence

[Field audit](../../../data/audits/chaiten-2008/README.md) · [Western evidence](../../../data/audits/chaiten-2008/west/CHECKLIST.md) · [Before inclusion](../../../data/audits/chaiten-2008/west/challenge/README.md) · [Seven sensitivity fits](../../../data/audits/chaiten-2008/west/influence/README.md) · [Lake comparison](../../../data/audits/chaiten-2008/teo/influence/README.md) · [Calbuco](../../../data/audits/calbuco-2015/README.md)

The 328-site field predicts a median bed about 238 times smaller than the estimated 2 mm at Chumildén by 2 June. Adding the settlement raises the integral of the median thickness map by 12.17%, mostly east of the vent. A mismatch at F30 worsens. The model can propagate the effect of a local error or learn a missing feature. Its response cannot identify either one. Adding a lake bed or changing its reading from 3 to 2 cm matters much less for this integral. Both the 330-site lake candidate and a separate 330-site inferred-load experiment exist. Check the [field identity](../FIELDS.md).

The [separate β and forest tests](../../../data/audits/chaiten-2008/supplementary/SENSITIVITY.md) also start from 328 observations. The two inferred β readings change the integral by less than 0.5% in all placements tested. Treating the forest description as a new local observation lowers the integral by 4.61%. These scenarios differ from the later 330-site edition that includes Chumildén and Lago Teo.

The [weather and plume review](../../../data/audits/chaiten-2008/west/transport/README.md) finds 10 close horizontal approaches among 864 modeled paths. Of those, all five launched on 28 May stay at fixed height. In 469 cases the trajectory ends early. Satellite brightness confounds plume and cloud. The [airport record](../../../data/audits/chaiten-2008/west/transport/rain/airport/README.md) preserves some reports despite the published account of gauge failure. Their instrument identity remains unresolved.

For Calbuco, [Table S3](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md) restores four upper and four lower bounds now used at face value. Three ranges have ambiguous signs. Two excluded sites also have explicit upper bounds. The [41.61% increase](../../../data/audits/calbuco-2015/SENSITIVITY.md) from adding those two as exact depths cannot be interpreted as a correction. CAL093 has a tenfold conflict in the original tables. The fitted area leaves a 239° gap.

The [183-site sensitivity](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/README.md) removes questionable preservation and ambiguous signs while keeping two reinstated upper limits. Many reports are later than the main pulses. Compare preservation and signs separately. In a different [204-midpoint experiment](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler/README.md), changing one held-out value alters which stations train the model for 21 of 102 validation sites at the 50% split. There are 22 examples because one site works in both directions. This property of the published preprocessing is not an estimate of bias. Test our own rules against the [independent protocol](https://github.com/siyulai21/tephra-fallout-isopachs/blob/44eba16a042de78f2c9918e0b94dc0ae0d5e2c35/comparisons/wrapped-angular-covariance/fold-independence/PLAN.md).

The [selection check](../../methods/report-selection.md) is synthetic. The seven opposed reports were identified after examining the responses. The eight restored limits are themselves a subset of the survey. A calculation at the named seven cannot by itself estimate the chance of a discrepancy somewhere among all eligible reports. Establish what could be fixed before a visit, which dates, thresholds and sites were genuinely eligible, and whether the selection rule uses fitted predictions. The source must support these choices.

## Next test

Test whether the model can account for the opposed Calbuco limits when those reports are withheld.

The [six verified fits](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/README.md) show a −1.16% shift in the integral of the median map after restoring eight bounds. At seven sites the central half of the smooth distribution is entirely on the wrong side of the threshold. This does not show how often such a field could give the reported observations. Separate the smooth field, local variation, independent errors and sampling history.

Follow the [paired comparison](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/pair/PLAN.md) before attributing the legacy 41.61% response to either station. For a separate predictive check, freeze the locations and prior geometry. Remove the opposed reports together, then ask about the chance of the recorded inequalities, jointly and separately, under the observation law. Quantify approximation and rare-event uncertainty. Compare against an explicitly location-blind noise control. Report previous exposure and the two observation dates. A negative result here is a sensitivity finding. If this is under review, check Chaitén regional rain comparisons against stations before inferring local preservation.

Reconcile flight dates and observations in reports 18–19. Compare the [transport hypothesis](../../../data/audits/chaiten-2008/west/transport/PLAN.md) with independent evidence for occurrence, timing and subsequent removal. Recheck the [rain gauges](../../../data/audits/chaiten-2008/west/transport/rain/GAUGES.md) against [Pierson et al. (2013)](https://doi.org/10.1007/s00445-013-0723-4), Table 1 and Fig. 3, including the contrary 0.3 mm at Huinay on 30 May. Test daily cutoff, missing coverage, instrument identity and distance to the settlement. Check for intervening results before repeating these tests.

## Decision

For Calbuco check the signs and independently resolve units, overlap and primary emplacement before changing any input. A 10% change in the global median-map integral calls for finer integration of the observation likelihood in the registered comparison. A smaller change does not validate a transcription.

A trajectory reaching the locality, a dry regional interval and a later ash cover each leave open the amount that survived in place. Revise the interpretation if direct evidence establishes a collection window, exposed substrate, layer identity or local transport history. Retain competing scenarios while those are unknown. If blocked, test Calbuco's lake assignments against the original sections and coordinates, including trace conventions.

## Recovery

An agenda-only session can identify which decisions followed the observations and what evidence would change them. The methods and expanded selections include `python -IS benchmarks/report_selection.py`. Use it to check the implications of selecting a subset. It cannot check the primary source.

For Calbuco in a full checkout start with `python -IS benchmarks/calbuco_thresholds.py`. Expect the 163 feed rows, 13 signed values or ranges and a separate numeric disagreement at CAL052. The default check reads the historical input, public ZIP and the discrepancy record. For a fresh reading of Table S3 add `--workbooks DIR` pointing at an authorized external copy. See [locations, terms and hashes](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md).

Run `python -IS benchmarks/calbuco_signed_results.py --tables-only` for the six released records, including in the expanded text selection. Check [existing case identities and recovery steps](../../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/REPLAY.md) before refitting. Use `python -IS benchmarks/calbuco_membership.py` from a full checkout to check the separate assignment result on 408 changes. Preserve both sources, uncertainties and selection before comparing forecast errors.

Run `python -m pytest -q tests/test_andes_chaiten_challenge.py tests/test_andes_chaiten_influence.py tests/test_andes_chaiten_lake_result.py`. Check the [intermediate packet](../../../comparisons/wrapped-angular-covariance/chaiten-coast/README.md) and [historical 328-site fit](../../../comparisons/wrapped-angular-covariance/chaiten-west/before/README.md) before using either in a new comparison. Keep the [older computational experiment](../../../comparisons/wrapped-angular-covariance/enco-conditioning/chaiten.md) separate.
