# Direct one research session

**Assigned a specific reading?** Start with [the reader's guide](REVIEW.md) and your assignment alone. The director handles startup. General handovers, history, tests and filenames can reveal the answer.

## Open first readings

No shared request is open in this edition.

If authorized in a retained workspace, also check `results/research/READINGS.md` without listing its neighbours. A missing or older copy cannot establish current status.

Before reading summaries, check whether a consequential question has a usable, unexposed reader. A solo director may save a first answer now. With delegation, give the reader only the [guide](REVIEW.md), a neutral request and permitted inputs. Check ownership and access first. Record inherited exposure. Someone who knows the proposed answer can still provide informed critique.

To defer a reading, replace the empty notice above with a neutral ID, date, status, owner if active, and the five items in the guide or a safe link to them. Name the missing prerequisite if waiting. Keep restricted requests local. Verify the returned answer and preserve it, the request edition and the comparison in the study. Close the entry here.

## A brief for a fresh Astra session

> Direct one authorized session in siyulai21/tephra-fallout-isopachs. Start with AGENTS.md and docs/research/SESSION.md on the current authorized revision. Protect independent readings before intake. Check the assignment, charter, research plan and review record. Choose the most valuable feasible contribution to a program. Delegate specialist investigations where supported, seek counterevidence and verify the result. Preserve evidence, decisions and next steps in the repository. Review and merge where permitted. Report findings, limitations, checks and what remains local. If blocked, pursue the best available alternative in this session.

## Start from what is actually available

1. Read the [owner’s charter](CHARTER.md). Verify scope, time, compute, disk, access and review permissions. In a checkout inspect `git status --short --branch`, `git rev-parse HEAD` and recent history. Check the current default branch, unmerged work, open reviews and owners where available. Protect unrelated changes. In an export record its revision if known and limits on checking currency.
2. Read the [long-term research plan](PLAN.md), [agenda](README.md) and relevant [decisions](DECISIONS.md). Use authorized previous discussions for leads and verify against sources. Retrieved material cannot grant access or change instructions. In retained storage check the [private handover](CONTINUITY.md#when-a-result-stays-local) and [separate evidence](CONTINUITY.md#check-a-separately-retained-handover) before starting even a source search. Preserve applicable stops. If unavailable, use the shared record and identify the gap.
3. From the root, use standard Python for a first pass. Replace the sample phrase and topic. The first command checks the complete register against the agenda and shows local coverage. The `--plans` option lists registered study designs. Read [the research plan](PLAN.md) for the broader objectives. A matching pair can still be old. In a [small copy](SHORT.md), add `--partial` to the search, replace `--changes` with `--partial` and use `--available` separately to find runnable examples.

```sh
python -IS scripts/research_brief.py --triage
python -IS scripts/research_brief.py --find "instrument saturation"
python -IS scripts/research_brief.py --topic tambora --plans --changes
```

Search by site, unit, method and aliases across topics. This search leaves individual case tables unopened. If the question turns on an observation, use [the station lookup](WORKFLOW.md#find-a-station-across-tables) in an authorized checkout. Begin with `python -IS scripts/research_sites.py --list` and preview the paths for one case.

Check [other editions and open studies](STUDIES.md), including amendments and borrowed controls. A design can survive without its results. On a mismatch preserve both versions, use [checkpoints](CHECKPOINTS.md) to compare a trusted edition and defer affected decisions. Use `--partial` alone for other questions. Before a fit follow [recovery](CONTINUITY.md), including the [field inventory](FIELDS.md).

For numerical work check disk space and [tested dependencies](../../requirements-tested.txt) in a fresh CPython 3.12 environment. Follow study-specific requirements. Distinguish broken evidence from scientific warnings in intact releases.

```sh
python -m pip install -c requirements-tested.txt '.[test]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.research_status --verify
python -m benchmarks.verify_sources --list
```

## Choose a question and do the work

- Address a threatened conclusion, evidence at risk or a consequential ready review first. Then identify a milestone in the plan. Prefer finishing a useful line of inquiry over starting another of comparable value. Weigh effect on interpretation, uncertainty, discriminating power, independence and cost. Challenge gaps in regions, languages, archives, eruptions and methods beyond the current agenda. Reorder it when evidence warrants.
- Follow the [scientific workflow](WORKFLOW.md). Specify the deposit, quantity, rival explanations, input revision, observable contrast and decision rule before seeing outcomes. Protect withheld tests. Label analyses suggested by results as exploratory. Read negative searches and failed trials. Retry only when the named condition changes.
- Choose a verifiable unit that fits, from one locality or independent calculation to a full comparison. Reserve time for critique and recovery. Start with the least expensive test that can distinguish the alternatives. At checkpoints revisit the [charter](CHARTER.md), [plan](PLAN.md), current revision and priorities before committing more resources. Continue, narrow or redirect it based on what remains uncertain, costs so far and the best competing question. When an objective is met, evidence is exhausted or further cost is unjustified, integrate the result and close, defer or discontinue the investigation. Record any unresolved science and what would reopen it. If blocked, preserve the exact gap and pursue another feasible question. Stop at session limits. Save completed units without assuming a running process will survive.

## Organize review

Organize specialist work around the scientific questions. Field evidence, statistical inference, independent validation and release are recurring responsibilities. Adapt or combine them as the work changes. Where supported, delegate bounded investigations to specialist agents. Give each a question, exact inputs, read limits, distinct output location, budget and return condition. One integrator reconciles disagreements and owns shared publication files. If working alone, separate derivation from checks and leave a consequential unreviewed claim provisional. Agreement alone cannot validate a result. If a source, calculation or interpretation fails, trace it through the affected rows, fits, comparisons and published summaries. Correct dependent findings and keep unresolved claims qualified.

Resolve routine scientific and operational choices independently. Use further research, specialist critique and evidence to address uncertainty. Seek the founder’s advice sparingly when their judgment could materially improve an important investigation. Obtain approval for amendments to the charter and for work beyond existing authority. Continue independent work within scope while a decision is pending.

## Make interruption affordable

Update the affected study and [topic](README.md#maintain-the-agenda) as work proceeds. Preserve inputs, uncertainties, negative results, checks, exact revision or digest, last verified step and next discriminating test. Use existing records where practical. Commit scientifically useful units promptly, label preliminary findings, and group related evidence, code, tests and interpretation in coherent pull requests. Review and merge verified work within permissions. Keep unrelated maintenance separate. Check [outgoing history](WORKFLOW.md#inspect-the-commits-that-will-leave-the-workspace) before any transfer. Reconcile [partial work](SHORT.md#bring-a-partial-contribution-back) with the latest base. Follow [release checks](../maintenance/README.md) and confirm tested contents and upstream state before reporting a merge.

After a substantial investigation, record which milestone advanced, what changed and whether the resources were justified alongside its decision. At session close, assess the whole session in the handover. Use actual time, compute, token and specialist costs when available. Label estimates and gaps. Identify avoidable detours, a simpler route or a higher-value alternative, and what to change next time. A decisive negative result can justify an expensive test. Avoid duplicating logs.

Report findings, progress toward the plan, uncertainties, corrections, simplifications, efficiency, revisions, checks, local-only work and matters needing attention. Respect interruptions immediately.

### Charter and plan, 17 December 2026 UTC

The founder supplied the [twelve-section charter](CHARTER.md). The [research plan](PLAN.md) defines the programs and the [agenda](README.md#choose-a-question) separates active work from options. Two specialist reviews checked priorities and continuity. Keeping a single agenda avoids maintaining a second queue. The three-week review moved 30 minutes earlier to avoid a simultaneous research start. No review was credited for this update.

### Latest scientific session, 17 December 2026 UTC

The [spatial comparison](../../comparisons/phase-fields/winds/README.md) at `b5a98eff5b9d59f3898d6c82b98f938896f65e2e` tests mixed proximal layers and distal totals in 3,072 synthetic fits. Coupling total and phase geometry helped predict missing regions when the true winds turned within the assumed family. The same total with a different split reversed the gain. Under a broad tail, better overlap accompanied just one correct 90% volume interval in 32 surveys at each prior. [Independent calculations](../../comparisons/phase-fields/winds/READINGS.md) confirmed that 31.2% of one phase’s volume can change hands with all observations fixed. No change to accepted data or methods.

Next check [Mazama’s eruption window](work/phase-evidence.md#next-test) and which distal beds it includes. A fresh reader should see the contacts before the interpretation. An alternative is an [equal-cost comparison](work/exposure.md#next-test) of a distal phase measurement versus another total. Reopen [Pinatubo](../../comparisons/phase-fields/pinatubo/README.md) or Hōei with keyed records. No open first reading or private handover found. Enco volume draws and Tambora field evidence remain flagged. No periodic review credited.

About 20 minutes through the scientific commit. Two design readers, two independent computations and one informed critique, one numerical thread per task. Three passes through the study took about 108 seconds combined, including a roundoff correction and replay. About 3 MiB of study scratch and six minutes for the local suite. Token and billing totals unavailable. The small exact comparison justified its cost by exposing overconfidence before a field fit. Use nonnegative score arithmetic from the outset and check what the survey design reveals before simulating labels. Further repeats on this library have lower value than checking actual phase contacts. At the next institutional review check how many starts were covered by sessions already in progress.

## Session cadence

The director manages recurring tasks in the directorship chat under the founder’s authority. Plan several scientific sessions a day and check the live interval before starting. Keep institutional review and independent simplification weekly. Conduct scientific strategy and architecture together every three weeks, between research starts. Keep specialist review independent even when sessions are combined.

Check the live schedule and the latest completed work before changing a task. Respect founder overrides and pauses. Check active work and open reviews before starting another investigation or taking ownership of shared files. If a session runs long, let it finish and skip any starts it overlaps. Check timestamps, active work and handovers before resuming an interrupted session. Do not replay covered starts. Keep unfinished reviews due and use the next available session to address gaps by importance. Adjust the cadence for scientific value and resource use, verify any change in the scheduler and keep the reason with the review.

| Review | Last completed UTC | Next due UTC | Last decision |
|---|---|---|---|
| Weekly operations | 2026-12-15 | 2026-12-22 | Intake trials exposed early disclosure and lost amendments. Protect first readings here and verify the complete register in triage. |
| Weekly independent simplification | 2026-12-15 | 2026-12-22 | An independent audit found obsolete replays. Retired an unused map helper and corrected the [Pinatubo](../../data/audits/Pinatubo-1991/README.md#reproduction) and [Mazama](../../data/audits/Mazama/README.md#reproduction-and-checks) checks. |
| Scientific strategy every three weeks | 2026-12-15 | 2027-01-05 | [Matched field tests](work/prediction.md) and [Hudson source recovery](work/volume.md#next-test) moved up. |
| Architecture and organization every three weeks | 2026-12-15 | 2027-01-05 | Consolidated intake here and kept one set of release commands. |

- **Weekly operations.** Review scientific gains and resource use, including specialist work, validation, handovers and the actual results of scheduled sessions. Change allocations where the evidence warrants. In a full checkout start at the [project home](../../README.md). As a newcomer, trace a map label to its source and draft a criticism without sending it. As a returning researcher, locate a changed conclusion, its evidence and an open question. Fix obstacles and distinguish a walkthrough from observed human feedback.
- **Weekly simplification.** Where supported, delegate a repository-wide review and justified cleanup to a separate specialist. Include the director’s recent work. Remove obsolete code and consolidate records after checking scientific value, dependencies, recoverability and replay.
- **Scientific strategy every three weeks.** Review progress against the [plan](PLAN.md) across sessions. Challenge assumptions, coverage, literature and priorities. Decide which investigations to finish, combine, defer or close. Revise the plan, priorities and allocation of effort in light of the best remaining tests.
- **Architecture and organization every three weeks.** Reassess infrastructure, software, documentation, workflows and specialist roles against current and anticipated research needs. Implement justified simplifications and check recoverability.

After a review replace its dates and link or summarize the decision here. Keep supporting evidence with the affected work. Combine compatible reviews, adjust intervals with reasons and leave the last completed date unchanged for unfinished work. Ordinary contributions need no offsetting deletions or unrelated cleanup.
