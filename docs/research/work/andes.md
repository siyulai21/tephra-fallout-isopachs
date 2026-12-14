# How much of the Chumildén ash was primary fallout?

Reviewed 2026-12-14 UTC at `ed14b0276690ae599c22e3e00f2dfb5be929f61a`.

## Evidence

[Field audit](../../../data/audits/chaiten-2008/README.md) · [Western evidence](../../../data/audits/chaiten-2008/west/CHECKLIST.md) · [Before inclusion](../../../data/audits/chaiten-2008/west/challenge/README.md) · [Seven sensitivity fits](../../../data/audits/chaiten-2008/west/influence/README.md) · [Lake comparison](../../../data/audits/chaiten-2008/teo/influence/README.md) · [Calbuco](../../../data/audits/calbuco-2015/README.md)

The 328-site field predicts a median bed about 238 times smaller than the estimated 2 mm at Chumildén by 2 June. Adding the settlement raises the integral of the median thickness map by 12.17%, mostly east of the vent. A mismatch at F30 worsens. The model can propagate the effect of a local error or learn a missing feature. Its response cannot identify either one. Adding a lake bed or changing its reading from 3 to 2 cm matters much less for this integral. Both the 330-site lake candidate and a separate 330-site inferred-load experiment exist. Check the [field identity](../FIELDS.md).

## Next test

Test whether independent weather and section evidence distinguishes fresh deposition from remobilized fine ash.

Reconcile flight dates and observations in reports 18–19. Compare the [transport hypothesis](../../../data/audits/chaiten-2008/west/transport/PLAN.md) with independent evidence for occurrence, timing and subsequent removal. Recheck the [rain gauges](../../../data/audits/chaiten-2008/west/transport/rain/GAUGES.md) against [Pierson et al. (2013)](https://doi.org/10.1007/s00445-013-0723-4), Table 1 and Fig. 3, including the contrary 0.3 mm at Huinay on 30 May. The airport rain gauge failed. Check for intervening results before repeating these tests.

## Decision

A trajectory reaching the locality, a dry regional interval and a later ash cover each leave open the amount that survived in place. Revise the interpretation if direct evidence establishes a collection window, exposed substrate, layer identity or local transport history. Retain competing scenarios while those are unknown. If blocked, test Calbuco's lake assignments against the original sections and coordinates, including trace conventions.

## Recovery

Run `python -m pytest -q tests/test_andes_chaiten_challenge.py tests/test_andes_chaiten_influence.py tests/test_andes_chaiten_lake_result.py`. Check the [intermediate packet](../../../comparisons/wrapped-angular-covariance/chaiten-coast/README.md) and [historical 328-site fit](../../../comparisons/wrapped-angular-covariance/chaiten-west/before/README.md) before using either in a new comparison. Keep the [older computational experiment](../../../comparisons/wrapped-angular-covariance/enco-conditioning/chaiten.md) separate.
