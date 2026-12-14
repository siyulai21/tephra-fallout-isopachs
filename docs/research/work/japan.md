# Which Fuji localities preserve the opening Ho-Ia layer in 1707?

Reviewed 2026-12-14 UTC at `5b1f02d94c63dee4c7f6940b4e0e10a841ad4c85`.

## Evidence

[Accepted 1707 audit](../../../data/audits/fuji-1707/README.md) · [Hōei source review](../../../data/audits/fuji-hoei-revision/EVIDENCE.md) · [Makuiwa sections](../../../data/audits/fuji-hoei-revision/makuiwa/README.md) · [2022 reinterpretation](../../../data/audits/fuji-hoei-revision/baba-2022/README.md) · [Opening location](../../../data/audits/fuji-hoei-revision/opening-relief/README.md) · [Grouped measurements](../../../data/audits/fuji-hoei-revision/grouped-labels/PROTOCOL.md) · [Other Fuji surveys](../../../data/sources/fuji-holocene/README.md) · [Their field reconstruction roster](../FIELDS.md)

The incumbent 69 readings target the opening fallout. MK-2, MK-4 and MK-5 probably preserve Ho-Ib where the opening bed was assumed. Pumice colour and individual clast chemistry overlap. The [Midono section](../../../data/audits/fuji-hoei-revision/midono-1986/README.md) and [33 historical records](../../../data/audits/fuji-hoei-revision/tsuya-1955/README.md) give no isolated thickness of Ho-Ia. Two terrain matches place the opening symbol 4.7 m apart. Geological uncertainty is larger. The nearest crater centre is roughly 224 m away. These checks leave the signed survey unchanged.

## Next test

Test the identities of MK-1 and MK-3 against whole sections and check for repeated observations.

Trace Miyaji (1984) Figs. 2–3 and the later mapped exposures. Compare lengths, azimuths, basal contacts, lithic and wood symbols, and the overlying sequence. Check the grouped-label results before using totals. A numerical match used to register a station cannot independently validate it. Retain unresolved alternatives. Predeclare site omissions alone and together, layer reassignment, location and vent contrasts before fitting. Include the inferred opening and all three crater alternatives.

## Decision

A probable later layer does not supply a zero for the opening layer. Where the exposure cannot be identified, bound its influence separately from the evidence for retaining it. Record the prior assignment, new reasoning and downstream consequences before releasing a revision. If the full section cannot be recovered, test a duplicate in the regional station ledger or recheck another Fuji plate. The S-18, S-22 and Ōsawa surveys describe different deposits.

## Recovery

For the separate S-22 investigation, run `python -IS benchmarks/field_candidates.py --case fuji-s22`. The 134-site edition is distinct from the 110- and 128-site fits. An identically named output directory is insufficient. Ōsawa and S-18 have 122 and 86 sites respectively.

Run `python -m pytest -q tests/test_pacific_hoei*.py tests/test_pacific_opening_relief.py` and the [offline replay](../../../data/audits/fuji-hoei-revision/EVIDENCE.md#offline-replay). Re-estimating placement from native imagery needs authorized sources. Check for a more recent signed case or explicit disposition before starting a new fit.
