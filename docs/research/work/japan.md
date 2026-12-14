# Which Fuji localities preserve the opening Ho-Ia layer in 1707?

Reviewed 2026-12-14 UTC at `f2724a75223e4a63d7ef03cfa67e4aabdd57b209`.

## Evidence

[Accepted 1707 audit](../../../data/audits/fuji-1707/README.md) · [Hōei source review](../../../data/audits/fuji-hoei-revision/EVIDENCE.md) · [Makuiwa sections](../../../data/audits/fuji-hoei-revision/makuiwa/README.md) · [2022 reinterpretation](../../../data/audits/fuji-hoei-revision/baba-2022/README.md) · [Opening location](../../../data/audits/fuji-hoei-revision/opening-relief/README.md) · [Grouped measurements](../../../data/audits/fuji-hoei-revision/grouped-labels/README.md) · [Other Fuji surveys](../../../data/sources/fuji-holocene/README.md) · [Their field reconstruction roster](../FIELDS.md)

The incumbent 69 readings target the opening fallout. MK-2, MK-4 and MK-5 probably preserve Ho-Ib where the opening bed was assumed. Pumice colour and individual clast chemistry overlap. The [Midono section](../../../data/audits/fuji-hoei-revision/midono-1986/README.md) and [33 historical records](../../../data/audits/fuji-hoei-revision/tsuya-1955/README.md) give no isolated thickness of Ho-Ia. Two terrain matches place the opening symbol 4.7 m apart. Geological uncertainty is larger. The nearest crater centre is roughly 224 m away. These checks leave the signed survey unchanged.

The [98-site candidate](../../../data/audits/fuji-hoei-revision/opening-candidate/README.md) adds 23 earlier map marks and eight measured sections. It omits two later-layer readings, revises one depth and moves one location. Use the [panel guide](../../../data/audits/fuji-hoei-revision/miyaji-visual/README.md) to check readings. [The column study](../../../data/audits/fuji-hoei-revision/miyaji-columns/README.md) supplies no additional stations. The earlier ledger’s B067 → MK-2 link is disputed by the [assignment study](../../../data/audits/fuji-hoei-revision/makuiwa-assignment/README.md). A 50 cm match does not identify a particular pit. Retain the named MK-1 and MK-3 observations provisionally.

## Next test

Compare geographic predictions for 63 unchanged sites using the fixed release and candidate training sets.

Follow the [paired protocol](../../../data/audits/fuji-hoei-revision/opening-study/PROTOCOL.md), including 129 complete and 40 withheld training designs. Check exclusions before fitting. A depth used to register a station cannot independently validate it. Separate the vent shift, phase decisions and new observations. Check the result with 61 and 62 omitted jointly and separately. The variant `mk2-position` adds **unnamed B067 at the 1984 position**. Use `restore-mk2` for the named later station. Keep an eye on the unsampled inner region, the far field and directions without observations.

## Decision

A probable later layer does not supply a zero for the opening layer. Where the exposure cannot be identified, bound its influence separately from the evidence for retaining it. Record the prior assignment, new reasoning and downstream consequences before releasing a revision. If the full section cannot be recovered, test a duplicate in the regional station ledger or recheck another Fuji plate. The S-18, S-22 and Ōsawa surveys describe different deposits.

## Recovery

For the separate S-22 investigation, run `python -IS benchmarks/field_candidates.py --case fuji-s22`. The 134-site edition is distinct from the 110- and 128-site fits. An identically named output directory is insufficient. Ōsawa and S-18 have 122 and 86 sites respectively.

Run `python -m pytest -q tests/test_pacific_hoei*.py tests/test_pacific_opening_relief.py` and the [offline replay](../../../data/audits/fuji-hoei-revision/EVIDENCE.md#offline-replay). Re-estimating placement from native imagery needs authorized sources. Check for a more recent signed case or explicit disposition before starting a new fit.
