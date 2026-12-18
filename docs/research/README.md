# Research priorities and handovers

**To direct one authorized session, start with [the brief](SESSION.md).** The research question is how thick the fallout was, where it went and how much fell. A precise integral can depend on a misidentified bed or an implausible extrapolation.

[Research plan](PLAN.md) · [Scientific workflow](WORKFLOW.md) · [Decisions and evidence](DECISIONS.md) · [Recovery after interruption](CONTINUITY.md) · [Separate studies](STUDIES.md) · [Proposed field fits](FIELDS.md) · [Field intake](../NEW_ERUPTION.md) · [Publication](../maintenance/README.md)

Study register · 80 designs · SHA-256 `162e613747a426082f4d5c83064cc863b345f741d2944721e8963b1fe084cb1f`

Check the complete list with `python -IS scripts/research_brief.py --check-register` before relying on a selection. See [the study guide](STUDIES.md) to reconcile differences and [the checkpoint guide](CHECKPOINTS.md) to compare a working copy with a trusted revision. An internally consistent copy can be out of date.

## Choose a question

**Publication work.** Check [what is due](SESSION.md#session-cadence) and weigh [unfinished integration](WORKFLOW.md#from-findings-to-published-products) alongside new investigations. The atlas now includes [Novarupta 1912](../../eruptions/novarupta-1912/README.md), [Hunga 2022](../../eruptions/hunga-2022/README.md), [Veiðivötn 1477](work/discovery.md#decision), [Aniakchak T1](work/alaska.md#decision), the [Fuji Speedway correction](work/japan.md#decision) and [Calbuco primary survey](work/andes.md#decision). Prioritize missing whole deposits and [worldwide coverage](PLAN.md#expand-worldwide-coverage) alongside remaining source audits. Keep the current decision with the topic.

**Active investigation.** Seek [independently marked fallout sections](work/phase-evidence.md#next-test) with dated contacts and a measured cumulative bed. At [St Vincent](../../comparisons/phase-fields/st-vincent/README.md) a named layer became more useful when nearby sums disappeared, even as forecasts worsened. At [Marella](../../comparisons/phase-fields/pinatubo/marella/README.md) and [Pollena](../../comparisons/phase-fields/pollena/README.md), apparent advantages also depended on geography. Resolve [the Novarupta thin-fall discrepancy](work/discovery.md#next-test) by tracing the original integral. Other options include Cotopaxi outcrop keys and [recovery records from repeated sampling](work/volume.md#next-test).

**Other opportunities.** The remaining rows list options in approximate priority order. Field recovery across all phases and joint modelling can each move forward independently. The [plan](PLAN.md) gives their milestones. A registered design alone does not imply active work.

First address new evidence that threatens a released conclusion, an integrity failure, a risk of evidence loss or a ready independent review. Choose the highest-impact feasible test after checking for intervening work. An available primary record may outrank a long calculation. A protected experiment can wait while other science proceeds.

| Investigation | Why it is here |
|---|---|
| [Jointly model phase fields and the full deposit](work/exposure.md) | Vary the coverage of sums and individual phases separately. Check omission as well as literal use of a layer. |
| [Recover fallout observations across all phases](work/phase-evidence.md) | Seek the Mount Bachelor contact depths and dated Pinatubo station records. Check for later ash and pumice after the first current. |
| [Enco and physically possible volumes](work/volume.md) | Keeping only the final depth can reverse the survey ranking. Seek the order and triggers of repeat drives and test for shared recovery conditions. |
| [Tambora 1815](work/tambora.md) | Trace the Bima and Moressa accounts. Reopen the trench question with original survey control and the five land distances with a station register. |
| [Mount St Helens 1980](work/helens.md) | Improved proximal evidence removed a large peak but exposed substantial distal failures. The revised medians underpredict at least 50 of 51 shared beds in each test. Resolve conflicting provenance near Spokane before grouping stations. |
| [Fuji and other Japanese deposits](work/japan.md) | The 93-site Hōei development fit puts 58% of its median-map volume inside the nearest station. The release covers 69 sites. Can western sections test that extrapolation? |
| [Calbuco and Chaitén](work/andes.md) | Calbuco’s revised 205 sites reduce median-map volume by 4.1%. Seek the dusting convention and a record of cover at CAL006. Seek a key to the western Chaitén sections. |
| [Salak Orange Tuff](work/salak.md) | The table search is closed until a new listing, mirror, field citation or change of access appears. Test the alternative sources against independent geology and check the units in the published calculation. |
| [St Vincent, La Palma and Martinique](work/atlantic.md) | Island observations can leave most fallout offshore. Check whether mapped stations, distance tables and layer descriptions agree before extending their reach. |
| [Alaska](work/alaska.md) | Multiple distinct eruptions allow controlled tests of narrow surveys, vent choice and noncomparable archives. |
| [Reclus R1](work/reclus.md) | The map and graph disagree and the dates test different horizons. Resolve which Benítez holes and beds can share one history. |
| [Survey design and missing volume](work/extent.md) | A good footprint can coexist with a large volume error. Test which distal measurements can reduce the ambiguity before collecting more of the same kind. |
| [Reporting limits and transport](work/trials.md) | A common location penalty gives a different verdict from separate penalties at each shift. Seek an independently justified receiving area and loss. |
| [Prediction and validation](work/prediction.md) | Distal coverage and even method rankings depend on survey geometry, repeated systems and the scoring population. |
| [Numerical reliability](work/numerics.md) | Screening and integration can mimic real effects. Isolate numerical losses before drawing physical conclusions. |
| [New surveys and neglected records](work/discovery.md) | Which explosive eruptions could [extend worldwide coverage](PLAN.md#expand-worldwide-coverage)? Trace measured sites through local archives and distinguish new eruptions from additional phases. |

## Inspect the current edition

A [partial copy](SHORT.md) can support a field cross-check or an independent calculation with only the standard library. Use `--partial` to display missing evidence while reading the handovers in a limited export. Run `python -IS scripts/research_brief.py --available` to see questions illustrated by local files, including a fallback for a session with only the agenda.

From the root run `python scripts/research_brief.py` for the next action on every topic or `python scripts/research_brief.py --topic tambora` for one complete handover. Add `--changes` to compare committed evidence between the review revision and HEAD. It uses local links from both handovers and the copy you are reading. It flags dropped links, counts additions and reports when an earlier list cannot be recovered. A newly linked file can predate the review. A missing list, a dropped link or a changed path needs inspection before advancing the review. This comparison cannot detect new studies elsewhere, renamed handovers in earlier history, changed external sources, uncommitted edits to the evidence or unseen reviews.

Run `python -m benchmarks.research_status --verify` to check current packet identities and file hashes. Add `--json` for exact input, archive inventory and engine digests. The [status command](../../benchmarks/research_status.py) reports integrity errors and scientific warnings separately. It checks raw inventory bytes against both the fit and its archive predictions. A null digest means that no inventory was registered. It checks the atlas against declared row sources and plates, matches fit and volume row identities to the atlas index and checks the survey shares against their volumes and nested regions. It also compares the case and catalogue summaries, checking the map, interval and warning values against their receipts. A consistent set of files cannot certify geology, recover an omitted field record or validate the fitted field. To test consistent but incorrect survey values, reintegrate with `python -m benchmarks.wrapped_angular.survey_extent --verify`. Check [survey extent](../../comparisons/survey-extent.md), [observations](../../data/inputs/README.md), [case reports](../../eruptions/README.md) and the [full checks](../../benchmarks/README.md). Historical trials use their own frozen rosters.

## Maintain the agenda

When priorities change, update the active investigation above. Keep a small number of related questions active. Record completed, deferred or discontinued work and its reopening evidence with the affected handover. Keep detailed ledgers, protocols, decisions and outcomes at their scientific home, with links from the handover. Use an existing topic as a model. When adding a new topic, include its file in the [short-session selection](short-session.paths) so that a partial checkout can still read the full agenda. Each file in `work/` has one link in the table above, a question as its title, and a line ``Reviewed YYYY-MM-DD UTC at `FULL_COMMIT`.`` Cite the full 40-character **already existing** revision examined. If the new evidence is in the same change, commit the evidence first or identify the starting revision and new files explicitly. No self-referential commit is needed.

The `Reviewed` revision is the starting point for `--changes`. A limited study, an editorial edit or a new mathematical example can be worth adding while other evidence remains unchecked. **Keep the previous review line in that case.** Date the scoped finding separately in Evidence, link its exact inputs and identify what remains unexamined. To advance the review, check the intervening evidence changes against the earlier review, account for affected conclusions and follow the [integration procedure](SHORT.md#bring-a-partial-contribution-back). Advancing the date can otherwise hide a change that predates the new study.

After the review line, add **one short paragraph** beginning with `> ` on a single source line. The brief shows it immediately before the first line of Next test. State the last finding or limitation for the leading question, the evidence needed to resume and an independent alternative if blocked. Keep the supporting links in the sections below. A topic can contain a complete comparison, an unverified design and a blocked source search together. Describe the specific investigation. Preserve an inconclusive outcome and name the evidence that would reopen it. When the public record is incomplete, state what can be verified within it. Keep information outside the scope of public release private.

| Section | Include |
|---|---|
| Evidence | Local links, strongest evidence for and against, status and limits. Distinguish a registered design or separate branch from a released conclusion. |
| Next test | A short first line that can stand alone, followed by the contrast, scope and independent check. Separate neighbouring questions. Say which analysis is a replay, which has a design and which still needs one. Identify mandatory checks that a shorter summary could miss. |
| Decision | The outcomes that would change the interpretation, what would not settle it, any blocking dependency and an alternative if blocked. |
| Recovery | A feasible command or source locator, expected evidence or counts, immutable versions where needed and the boundary for safe resumption. |

Use ordinary inline Markdown links to regular files or directories in Evidence. Enclose a path with spaces or parentheses in angle brackets. The [reader tests](../../tests/test_research_brief.py) show examples. Reference definitions and symbolic links can obscure the path that changed. The brief reads a restricted form of Markdown. Keep any decisive paths explicit even if they also appear in a table, image or external reference.

When an inference depends on one row, put the survey code in the handover and link the underlying table or its focused directory under Evidence. Include its source and the replay that would catch a change. A link to a study summary alone misses a revision to a sibling data file. Check that `--find` locates the station and that `--changes` would flag the decisive paths. Use the most specific check available. A successful case replay covers only its listed commands.

For studies continuing on separate revisions, [leave a traceable design and next check](STUDIES.md#leaving-work-another-researcher-can-find). When a question closes, link the result and replace its test with the next discriminating question. Retire a finished topic from both the table and `work/` after recording the decision with the study. Git retains the history. Refresh the order when scientific priorities change. For a control filed in another topic use its [exact registered link](STUDIES.md#when-a-control-is-filed-elsewhere) in the relevant paragraph. Verify with `python -m pytest -q tests/test_research_brief.py tests/test_research_history.py` and `python scripts/check_repository_navigation.py`.
