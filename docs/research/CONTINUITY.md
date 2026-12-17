# Continuing the research after an interruption

The repository holds the field evidence, decisions, immutable experiments and replay commands. A live calculation may also have private scratch files. The next researcher should be able to reconstruct a result on another machine with the same source rights.

## First review

1. Before opening prior results, check [independent readings](SESSION.md#open-first-readings) if an assignment has not already been made. Use [the session brief](SESSION.md) to establish the revision, resources and scope. Read [the project instructions](../../AGENTS.md), [research plan](PLAN.md), [current priorities](README.md), open reviews and experiment designs. Inspect relevant local changes and coordinate ownership before touching shared files. Use the [study register](STUDIES.md) to locate a protocol that has not reached the default branch. If only a copy survives, [verify its exact edition](STUDIES.md#recover-a-registered-design-without-its-branch) before using the design.
2. Use `python -m benchmarks.research_status --verify` in the [tested environment](../../requirements-tested.txt) to distinguish released packets from work in progress. Resolve mechanical failures first. Keep scientific warnings visible.
3. Check current workers, publication locks and verified receipts **before** restarting a fit. Terminals and research sessions can disconnect while the underlying operating-system processes keep running. A process id can be reused. Match its command, working directory, source and target. An old progress line or an unlocked file on disk cannot establish that a job is active. A worker may also be between cases.
4. Rejoin a live investigation by its question, immutable revision, data digest, target directory and next check. Give each worker one disjoint set of outputs. Designate one owner for the registry, release, packaging and merges. When session context has been lost, independently recheck interpretations against primary sources and recent commits.
5. Continue the most consequential open question with available evidence. Keep an unverified result or missing source separate from the released programme. Leave both an explanation and a reproducible next test if a question cannot be resolved yet.

A transfer cut between two complete register rows can leave an apparently valid design selection. Compare the [agenda and complete register](STUDIES.md#first-pass-from-any-source-tree) even when recovering one study. When branch information is available, [compare the working edition and check the needed steps separately](CHECKPOINTS.md). Preserve the original private listing and its trusted digest if authorized. Keep an incomplete or changed selection apart until resolved.

## Checkpoints during active work

During an already authorized multi-day calculation, review at each completed stage or about every six hours if still active. This is distinct from [the interval between research sessions](SESSION.md#session-cadence). An interrupted session may have lost all scratch. Budget a recoverable unit accordingly.

| Check | Record |
|---|---|
| Capacity | CPU time per completed case, change in verified counts, free space, memory and concurrent work. Rebalance on evidence of a bottleneck. |
| Evidence | Which location, unit, source or phase might change the inference. Keep original and superseding rows traceable. |
| Integrity | Revision, exact inputs, expected cases, completed verified cases, incomplete writes, locks, warnings and missing checks. |
| Scientific status | Design fixed, running, evidence under review, verified development finding or released. Keep prospective accuracy hidden until its registered checks permit access. |
| Handover | Public evidence path, next discriminating test and reproducible commands. Keep local paths and restricted documents in private working notes. |

## Recover without the original workspace

With two authorized handover ZIPs and their separately trusted hashes, [compare the selected sources offline](SHORT.md#compare-two-handovers-offline). Record both revisions and scopes. Check for new controls as well as changes to old ones. A difference in scope alone can explain a file appearing in just one selection.

Read the [handover](README.md), relevant study design and most recent reviewed evidence at their recorded revisions. Check for a newer branch or review. A named commit may be absent from a shallow clone. Check with `git cat-file -e 'REVISION^{commit}'` using the recorded hash. Where permitted, obtain that exact history from the canonical remote. If unavailable, record the gap and work on a different test. Do not substitute today's catalogue or solver in a locked comparison.

| State at intake | Safe next action |
|---|---|
| Only the design survives | Recreate the exact inputs in a fresh ignored location. Verify their identities before attempting one feasible unit. |
| A durable partial record survives | Check membership, input hashes, code, versions, statuses and existing writers. Resume only compatible, unclaimed units using the study reader. Keep invalid and conflicting copies for diagnosis. |
| A result survives in private scratch | Treat it as unverified until its receipts and origin have been checked. Publish only permitted evidence after review. If preservation is restricted, give a lawful reacquisition path or describe the unresolved gap. |
| A previous worker may have finished elsewhere | Reconcile reviews, remote revisions and available receipts. Coordinate ownership or switch topics if a conflicting writer cannot be excluded. |
| Rights, time or compute prevent completion | Save the smallest defensible result, failure condition, next command and decision rule. Preserve protected tests. Choose a different tractable question. |

Scratch paths, worker names, session identifiers and an old progress count are poor recovery keys. Only count results available to this session that pass the study's checks. Keep unpublished or blinded material in appropriately restricted storage when authorized. Never put private outcomes into public Git history for convenience.

## When a result stays local

An authorization limit can apply to an analysis even when the method, paper or data set is public. A second researcher may encounter a verified result locally and only a design in the shared history. Do not repeat the experiment automatically or infer permission from its presence. Work within the authorized storage and audiences. If a review blocks transfer, keep the affected work separate from any outgoing history, including parents of merges.

In an authorized retained workspace, use an existing private handover if present. For this checkout the conventional location is `results/research/README.md`. Check that storage, sharing and lifetime are suitable **before** writing a note. Git ignores this path by default. Ignoring a file provides neither confidentiality nor persistence. Keep notes with the restricted work under the same controls when necessary. The agenda reader never opens local notes. Avoid storing credentials, accounts and private retrieval URLs even in the note.

Link the work under the name a later researcher will look for. Include the site code or alias, the latest decision, what would reopen it and the specific check that can still run. If a source search ended, put its stopping condition next to the link. Date any record that supersedes older instructions. Keep the record short enough to maintain.

| Question | What to leave for the next authorized reader |
| --- | --- |
| What exists? | Topic, design revision, UTC check date, exact input and code identities, output location or lawful reacquisition path. Distinguish unpublished, sealed and released. |
| What can be inspected? | Review boundary, allowed checks and transfer limits. For a sealed study leave only the permitted status and count checks. |
| What survived? | Verification command, expected receipt or digest, warnings and unresolved comparisons. Preserve originals in approved storage. Record which parts are reproducible if this workspace disappears. |
| What next? | First discriminating check, trigger for reopening a blocked action and an independent fallback. |

A checksum can pass even when the analysis needs an unlisted file. When the result matters and permissions allow, test a replay in a fresh private directory with only the declared inputs and a known runtime. Keep the original evidence untouched. Disable downloads and check for reads from the old working directory. Include references opened indirectly, such as coordinate tables or edition registers. Verify a small complete calculation against its recorded outputs and require a successful final exit. An interrupted log may contain an earlier success message. Preserve any gap with the step that failed and distinguish a verified inventory from a reproduced calculation. Respect blinding throughout.

If the workspace does not survive, recover from the latest shared revision and the published study design. Mark the private result unavailable. Recheck the accessible evidence or perform a new, explicitly identified replication only if its value justifies the effort. Keep the programme moving on independent problems. Do not ask the founder for routine prioritization.

### Check a separately retained handover

A public selection can pass every check while a required private result is missing. Keep a short dated note with each completed private stage. Identify the topic and aliases, public revision or packet digest, previous stage superseded, last verified unit, named files, permitted checks, replay and next decision. Mark a stage complete only after checking the declared inputs, outputs and final exit. Keep the preceding stage intact until its successor is verified.

Where allowed, keep a separate trusted record of **which stage is current**, its file count and the SHA-256 of its entire manifest. This can be a line in an independently retained authorized research log. Keep both the files and the record under the appropriate access restrictions. An old digest and an old collection can agree perfectly. Never establish the current digest from a possibly incomplete copy. A checksum alone cannot recover a file.

**Name the starting file.** If a receipt covers `README.md`, leave that file intact. A later stage can use a new directory or add a distinct index and manifest beside it. For example, an authorized log for a second stage might say

~~~text
Study and scope     | current stage and date | earlier stage
Base revision       | working directory      | current index
Manifest path       | SHA-256 copied from the verified record | listed file count
Replay command      | required inputs and permissions        | expected check
Last verified step  | unresolved risks and stopped actions   | next test
~~~

Copy digests directly and check the full strings. If a new stage claims to include the previous collection, compare it to the independently saved earlier receipt. Check that the older manifest and all its entries are still present with the same names and bytes. A match to the newest receipt alone cannot prove what the earlier author supplied. Resolve a mismatch before using the affected step. With a permitted clean copy, repeat the check and run the reviewed command from the **named working directory** using only the declared inputs. Distinguish a missing dependency from a failed scientific comparison.

For a small study, use a simple `sha256sum` manifest in its own directory. For example, from a new private stage in a trusted workspace, after checking these **three** illustrative files and the planned inventory, run

~~~bash
set -euo pipefail
umask 077
(set -C; sha256sum -- README.md PLAN.md step/verified.csv > SHA256SUMS)
sha256sum --strict -c SHA256SUMS
sha256sum SHA256SUMS
~~~

Keep an interrupted manifest separate. Before recording the stage as ready, reconcile every path, verify the expected count and test the intended replay. Never list confidential outcomes in a check for someone restricted to status information. Prepare a separate status-only record where appropriate.

On resumption the optional [handover checker](../../scripts/research_handover.py) also works in the small public selections that contain it. It requires standard Python 3.11 or 3.12 on POSIX. From the checkout or selection root, set `manifest` to the authorized file and `digest` and `count` to the separately trusted values. Even the manifest can reveal study details. Respect blind review boundaries.

~~~bash
python -IS scripts/research_handover.py "${manifest:?}" --sha256 "${digest:?}" --count "${count:?}"
~~~

By default only the manifest is read. **If every listed file may be inspected**, repeat that command with `--files`. This streams each listed file for SHA-256 comparison without running it. A failure names a row where possible. Use a stable, trusted directory and parents, with no concurrent writers. The reader accepts up to 1 MiB of UTF-8 inventory. Each line has a lowercase digest, two spaces, a unique relative name using forward slashes, and a line feed. Use simple printable names without dot components, hidden components, surrounding spaces, backslashes, colons or links. Avoid files that differ only by case.

Record whether the local record was unavailable, the manifest alone matched, or all listed bytes matched. Report replay separately. A missing or changed file leaves the dependent step unresolved. Preserve it and investigate the discrepancy before proceeding with that step. The script cannot identify omissions in the original list, inspect unlisted work, confirm authorization or establish which edition is latest.

When changing sessions, compare the date, stage and digest with **the latest independently retained receipt you can verify**. If an earlier collection and its receipt were restored together, both checks above can succeed while a later decision is missing. Keep the earlier verified work. Look for superseding stages or stopped actions before repeating the next test. Without a trusted later record, state the exact edition you can establish and leave its currency open. A newer public checkout cannot by itself resolve the status of a private study.

## Check which software produced a result

Identify the input edition, software source and report edition separately. In the [historical forecast archive](../../comparisons/wrapped-angular-covariance/calibration/lineage/README.md), 29 reports carry seven engine hashes. Only one report matches the software in the same archive. Some changes alter a digest without changing predictions. A model fitted on a subset can also have a [different direction rule](../../comparisons/wrapped-angular-covariance/calibration/lineage/DIRECTIONS.md) from the full survey.

Before rerunning a fit, compare the recorded source inventory and calculation settings with a candidate revision. Check the training and target rows and the recorded direction in each held-out split. Use overlapping predictions and numerical checks to test the match. Report whether the exact revision was recovered, an assembled source set matches the recorded digest, or another engine merely reproduces specific outputs. Keep failed provenance checks visible. For a new study preserve a full revision for every input, driver and solver, with runtime and dependency identities, even if one revision supplies all of them.

## Which calculation is being recovered?

- **Proposed field fit.** Start at [the intended case roster](FIELDS.md). Compare its entries to verified local receipts, including planned fits that have no output. Rebuild a single case from its recorded input and model versions when needed.
- **Released survey.** Check the case's audit and accepted-input digest. Use the [publication workflow](../maintenance/README.md). The fit command's `--resume` option reuses a compatible verified packet. It does not make an interrupted numerical solve restartable midway through a matrix factorization. Preserve an invalid or incompatible directory for diagnosis and use a fresh destination for a changed experiment.
- **Paired transport trial.** Use [the frozen catalogue and recovery instructions](../../comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md). Check both the data edition and the engine. The 180-site historical Mount St. Helens input must stay in the 29-survey comparison even though the current principal survey has 206 observations.
- **Completed prospective experiment.** All 252 fits passed the registered checks. [Verify the published archive](../../comparisons/wrapped-angular-covariance/calibration/synthetic/REPLAY.md) without retrieving a private transfer or repeating the fits. Treat these scores as development evidence for subsequent studies.
- **New protected experiments.** Define a fresh roster and release rule before fitting. The [checkpoint reader and joiner](../../comparisons/wrapped-angular-covariance/calibration/RUNS.md) and [private transfer guide](../../comparisons/wrapped-angular-covariance/calibration/HANDOFF.md) show how the completed trial protected its outcomes. Count only validated receipts, leave conflicting duplicates visible, retain the trusted digest separately and restore only into a fresh directory. Use the [interruption table](../../comparisons/wrapped-angular-covariance/calibration/RUNS.md#restart-and-verify) before a retry. An empty reserved array can belong to a live fit. Reassign a stranded identity only after confirming the stop, using a separate worker folder. Protect entire command runs from revealing private diagnostics. Package quiet, complete studies into fresh directories and reject installations still marked incomplete. Without authorized private storage regenerate the missing fits from the frozen design.
- **Partial sections and local covariance.** Keep [the observation process](../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) separate from [how variance is assigned to the deposit](../../comparisons/wrapped-angular-covariance/field-identity/design.md). The [archived forecasts](../../comparisons/wrapped-angular-covariance/partial-exposure/RECOVERY.md) cover all 116 original fits and can be rescored with the standard library. The first comparison changes held-out bed scores. The second can change a volume without changing any bed scores.
- **Source revision.** Preserve previous inputs in history. Rebuild the source record, map links, duplicate checks, model inputs and presentations together. A legitimate change of observation edition does not invalidate an earlier test of a fixed edition. Identify both.

A successful restart is evidence about reproducibility. Whether the model represents the original ashfall still depends on field geology, local preservation and behaviour beyond the sampled area.
