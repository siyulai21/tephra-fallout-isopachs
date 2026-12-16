# Find related work before starting a study

A recorded design can exist before the analysis, while work is under review or after results are released. A new checkout can have just one branch. The [study register](study-register.csv) links selected investigations at risk of duplication to a specific copy of the design and a concrete check. It complements the [agenda](README.md), which ranks the scientific questions. A registration records prior choices. It does not confer priority, permission, evidence of completion or a claim of blinding.

## First pass from any source tree

```sh
python -IS scripts/research_brief.py --check-register
python -IS scripts/research_brief.py --find saturation
python -IS scripts/research_brief.py --topic andes --plans
```

`--check-register` requires one matching receipt near the top of the [agenda](README.md). It checks the complete CSV byte stream and design count, even if you intend to verify just one study. A transfer ending on a row boundary can otherwise drop a mandatory amendment without breaking the CSV. The search, design and history readers check this receipt before selecting a subset. Earlier agendas without one still allow inspection with a coverage warning. The explicit check fails if the receipt is missing. Use `--partial` alone when only the agenda is intact.

Check the edition separately. An outdated agenda and its own outdated register can match. For a verified handover, compare the digest supplied independently of the transfer. In a checkout follow the [checkpoint guide](CHECKPOINTS.md) to compare the working guidance with a branch, including approved records of completed steps beyond the design. Keep listings and their original digests private.

`--find` searches all handovers and the topic, question, path and next check of each registration. It removes accents and treats punctuation as spaces. Text queries can match substrings. A query containing digits requires whole outer tokens and allows spacing at letter–digit boundaries. For instance `AC05` finds `AC-05`, and `S-22` finds `S22` without matching “sites 229”. Keep leading zeroes and distinct number groups. Search for `T83-27` and `T84-27` separately. Try regional spelling, older names, site IDs and the scientific method separately. It does not search source documents, result files or review discussions. Use `--partial` together with `--find` in an export. A handover can mention a problem whose study is filed elsewhere. For instance the section and trials topics both concern observation limits.

The same search also matches selected [short examples](SHORT.md#select-a-feasible-question) by question, method filename, topic or guide heading. These hits have a separate count. They can appear even when a partial checkout omits the example files. Search does not index the programs or read their results.

For each listed design the report gives a question, the state of the **local file**, a check and an immutable GitHub link. It needs no packages, history, outputs or network. Change `andes` to any topic from `python -IS scripts/research_brief.py`, or omit `--topic andes` for the full list.

| State | What to do |
|---|---|
| Matches here | The public Markdown file has the registered bytes. Locate its data, executable, later amendments, checks and results separately. Look for a superseding study. |
| Differs here | Inspect intervening changes and line endings. Preserve both editions until you know which one governed which runs. |
| Absent here | Follow the fixed link through an authorized source. Check other revisions and reviews even when the checkout looks current. |
| Unreadable or skipped symbolic link | Use a verified source copy. Do not assume there is no study. |
| No entry | Check the topic, relevant archives and recent work. The register is selective. |

If access stops at the export, report the revision and checks that were possible. A useful independent reading of an existing source can proceed. Defer a competing refit or an irreversible release that needs a missing protocol. For example, if a new Reclus plan is unreachable, test signed stratigraphic limits against a section already in hand, or independently audit the [Enco comparison](../../comparisons/wrapped-angular-covariance/volume-prior/replication/README.md). Do not label a retrospective test prospective.

## When a control is filed elsewhere

A focused `--topic NAME --plans` includes the topic's own registrations followed by **direct citations of registered editions from other topics**. An unfiltered list or search reports each design once in its original topic. Keep one registration per path and revision. Use the exact GitHub blob URL printed by the reader in a normal Markdown link in each affected handover. A section fragment, angle brackets around the destination and an optional Markdown title are fine. Prefer inline links. The reader also counts a literal URL in a reference definition or example, even when the reference is unused. It checks no website. Check the focused list after editing a handover. Use inline links for local evidence so that the reader also checks the file paths. A different revision, folder, relative path or title cannot attach the record. Focused readers and searches flag unselected revisions at the same path on standard error. Use `--find` with that path and decide which scope applies. Checks and copies still cover only the selection. Follow renamed designs and indirect dependencies separately.

State what transfers and what stays separate. For example,

- In [numerics](work/numerics.md), the concentration study needs a likelihood check for the point-only reconstruction. A second correction filed under volume governs only the rare-class test, for **both** stored and complete laws.
- In [volume](work/volume.md), the Misti design borrows a stored-model method from that study. A separately registered field comparison uses the same inputs. Neither relationship extends the full rare-class experiment to Misti.
- In [discovery](work/discovery.md), the three Anchor Point studies constrain one fallback option. They have no role in the first Cotopaxi search.

Check both directions where a missing dependency could change an interpretation. If a design changes, retain the earlier edition and explain which runs each version governs. Before relying on any list, search by name and path as well. A citation is a lead. It cannot establish completeness, completion or access.

## Check beyond the register

Inspect current [open reviews](https://github.com/siyulai21/tephra-fallout-isopachs/pulls), including drafts, titles and proposed files. Look for studies by eruption, historical names, unit, method and archived survey name. Compare with the base and current decision record. A branch may contain changes already merged under different identifiers. An earlier draft can also be an important source of counterevidence. Respect any explicit holds. For example, [the local direction proposal](https://github.com/siyulai21/tephra-fallout-isopachs/pull/102) was left for review while [a later decision](https://github.com/siyulai21/tephra-fallout-isopachs/pull/104) changed the method. The proposal alone cannot establish the current default.

In a checkout, check the known references and history for the relevant paths. For example, to investigate Tambora,

```sh
git branch --all
git log --all -12 --oneline -- data/audits/tambora-1815 data/sources/tambora-1815 docs/research/work/tambora.md
git status --short -- data/audits/tambora-1815 data/sources/tambora-1815
```

`git log --all` sees only local references. Where authorized, check current upstream heads and reviews with the repository service. For an established `origin`, `git ls-remote --heads origin` lists head names and hashes without changing your checkout. Review branch names are clues. Unrelated names, changed heads, rebases, closed reviews, shallow history or inaccessible repositories can hide relevant evidence. Inspect individual public paths and metadata before deciding whether to retrieve more. Avoid pulling a second copy of large historical rasters for an ordinary source check.

If the registered commit is already available, `git show REVISION:DESIGN` reads its design. For a concrete check, `git show 94e17244a8ac4e37d870dabc3dba72c4dbcb5e9b:data/audits/tambora-1815/accounts/PLAN.md | sha256sum` should give `e067ac8fd124040a12460a078f94286bde92d47087ba27e1f60a6b10054d3c7a`. Check for Git errors before using any digest. Use the full commit and repository-relative path from the register. Compare planned inputs, observed identifiers and numerical policy, including exclusions, prior exposure to data and the criterion that would settle the question. Read the study’s amendments in order. Before touching any calculation follow the [interruption checks](CONTINUITY.md). In particular, do not inspect sealed experimental outcomes to determine progress.

## Check what would survive a fresh checkout

A study can have a valid link, a matching file here and no known branch retaining its revision. This matters especially before consolidating work or retiring a branch. Keep the register and the original chronology recoverable. A later copy of a plan by itself cannot establish that it preceded access to the outcomes.

From a trusted checkout with the [history reader](../../scripts/research_history.py), Git supporting `--no-lazy-fetch` and standard Python 3.11 or 3.12, review the current remote identity first. Where authorized, take a **private** snapshot of the branch names and commit IDs. Use a new file. Keep the capture time, repository and any visibility limits with the result. For example in Bash,

~~~bash
heads=$(mktemp) &&
  git ls-remote --heads origin > "$heads" &&
  python -IS scripts/research_history.py --heads "$heads" --against main
~~~

Use the verified default branch in place of `main` if different. Only `git ls-remote` contacts the remote. For a previously saved list set `heads` to its path and use the last line alone. Add `--json` to identify the supporting branches, or `--topic trials` to check one handover, its own plans and its direct citations of registered editions filed elsewhere. Keep the listing and branch names out of the public record. A review needs a known branch whose ancestry includes the stated commit. A registration also needs the **regular file at that commit and path** with the exact registered digest. A newer version or deletion on that branch can coexist with a verified historical file.

- If any check is unresolved the reader exits unsuccessfully. Missing commits, incomplete trees, shallow history and unexamined heads can prevent verification. Check the immutable path through an authorized repository service. Avoid claiming either disappearance or completion. A mismatched digest requires investigating the edition before using it.
- For a partial branch count, [check ancestry with a separate local history](CHECKPOINTS.md#check-ancestry-when-the-checkout-lacks-branches). This can work with commit objects alone. Keep the checks for actual study files in the working checkout.
- If only one supporting branch is known, check its fate before depending on it. If authority and rights permit, preserve the original study with its history and evidence. Recheck from the receiving side. Otherwise identify the gap and a feasible alternative. A second branch in one repository still shares its failure modes.
- The check reads the **working** handovers and register against the supplied list. It makes no requests, switches no branches and reads no unregistered outcomes. Success establishes neither currency of the list nor availability of the rest of a study. It gives no permission to transmit anything. For studies spanning branches record the exact editions of the plan, driver, model, data, and separately released controls.

## Recover a registered design without its branch

A fresh session can have the agenda but lack most of the design files. If a trusted checkout still has the original Git objects, preserve a **separate private copy** of the protocols at risk, where retention is permitted. Set the shell variable `private` to an existing, absolute path to authorized private storage. Use a fresh destination under it. Read the proposed selection and check for explicit holds before saving. The [design reader](../../scripts/research_designs.py) makes no network requests.

~~~sh
python -IS scripts/research_brief.py --topic numerics --plans
python -IS scripts/research_designs.py --topic numerics --save "${private:?set private first}/new-designs"
~~~

Keep the exact register edition with the research notes. For example, the numerical selection includes the likelihood and budget amendments at their own revisions. Omit `--topic numerics` to select all registered designs after the same review. The program requires each registered commit and a regular, digest-matching Markdown blob at the named path. It checks all requested objects before creating the directory. It never uses working copies of those design files. It will not update an existing destination. Keep an interrupted write separate until verified.

For a later authorized session use a trusted agenda and register from the recorded edition. The same command verifies the selected files in either that dedicated copy or a larger collection. This check uses standard Python, even outside Git.

~~~sh
python -IS scripts/research_designs.py --topic numerics --verify "${private:?set private first}/new-designs"
~~~

- Each printed path under the supplied directory is `FULL_COMMIT/repository/relative/path.md`. Read only verified documents. The command checks exactly the selected paths against the agenda's register. It does not follow symbolic links inside the copy or certify other contents. Check later amendments separately. The same path can have several distinct editions.
- With no authorized copy, obtain the exact raw Markdown at the registered revision from an authorized source if possible. Preserve line endings and directory structure. A missing file, nonmatching digest or conflicting amendment leaves the question unresolved. Pick an independent calculation or another investigation if the design is required and cannot be recovered.
- A verified copy preserves instructions and prior decisions. It cannot establish historical precedence, the integrity of a different revision, the presence of inputs or the completion of a run. Check ancestry separately. Linked files can still be missing. Keep the private location and any restrictions in [local custody notes](CONTINUITY.md#when-a-result-stays-local). Sharing a copy requires its own rights and review.

## Leaving work another researcher can find

1. Keep the design with the study. For a prespecified test, commit the design first and verify which authorized revision is durably retrievable. Record changes in a separate amendment with prior exposure disclosed.
2. When substantial work will continue separately, put a pointer on the shared branch as soon as practical. In `study-register.csv` use the topic name, a plain study name, full reachable commit, public Markdown path, lowercase SHA-256 of the exact Git blob and one useful check. A row can point to a preserved copy on a later revision with identical bytes. The original chronology remains with the study. Keep linked designs reachable. A hash is not storage.
3. Once results are reviewed, link them and their tests from the [topic handover](README.md#maintain-the-agenda). Remove a redundant row when readers can find the study and its rationale there. Follow the links from the new topic to the exact design in a checkout of the shared revision. Compare its bytes to the retiring digest and account for any edition change. A link to a result can survive deletion of its plan. For a topic split, retain the old search terms and identify where the work moved. See [the Reclus designs](work/reclus.md#recovery). Retain separate entries for unresolved extensions or amendments. Reassign active rows before retiring a topic.
4. For a deliberate register change, reconcile the additions, removals and exact amendments with the previous trusted list. Keep UTF-8 and LF line endings. Update the single `Study register ·` line in the agenda in the same revision. Use the verified number of design rows excluding the header, and the digest of the final file from `sha256sum docs/research/study-register.csv`. Never update the receipt simply to accept a mismatch. Run `python -IS scripts/research_brief.py --check-register`.
5. Check `python -IS scripts/research_brief.py --plans` and `python -m pytest -q tests/test_research_brief.py`. Verify each newly registered blob independently against the stated revision. The offline reader compares only local file bytes. Private paths, credentials, protected results and unlicensed material stay out of this index.

For an interrupted review, record the **last verified unit and what remains unchecked** in the scientific record. Include a way to reproduce a missing unit without depending on the current machine. When there is no durable copy yet, describe the loss risk explicitly in the handover and do an independently checkable smaller task first.
