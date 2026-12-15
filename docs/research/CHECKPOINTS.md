# Can another session resume this calculation?

A plan can be easy to retrieve even when a later research note has disappeared from every visible branch. A retained checkout can still read an old commit after its last branch moves. And a valid register in a stale checkout can omit a new amendment.

Use the [history reader](../../scripts/research_history.py) to check these questions separately before continuing a study or relying on an unmerged edition. Use a trusted checkout, Python 3.11 or 3.12, Git supporting `--no-lazy-fetch`, and an authorized private listing from `git ls-remote --heads`. Check the repository, current default branch, capture time, visible scope and later reviews separately. The reader works offline and changes nothing in the checkout.

## Check a small copy first

Run `python -IS scripts/research_brief.py --check-register` from the root of the checkout or an authorized reduced packet. It compares the register with the [agenda receipt](README.md) before any selection by topic. It needs only standard Python. The [study guide](STUDIES.md) covers disagreements, older copies and intentional updates. The rest of this guide requires the history scripts and local Git objects.

## Establish the working edition

In the following commands `heads` is the path to the saved listing. Substitute the selected branch name for `main` if it differs. Keep branch names, paths and reports private.

~~~bash
python -IS scripts/research_history.py --heads "${heads:?set heads first}" --against main
~~~

Read the selected commit ID in the report. Compare it with the independently established default revision. `--against` compares **working bytes** with the corresponding Git entries. It checks the standing instructions, session brief, agenda, register and topic handovers. It also checks the procedure, decision, field, study, review, checkpoint, continuity and short-session guides, the candidate list and handover selection when present in either edition. The [exact set](../../scripts/research_checkpoints.py) is deliberately limited. Other notes, the software, scientific inputs and outcomes need their own checks. A matching edition can coexist with a different branch or uncommitted work elsewhere.

This catches a stale register even after the current branch tips become available locally. For a mismatch, preserve the working changes and inspect the selected edition before deciding which work is still open. A sparse copy may need guidance files or a different investigation. A saved branch list cannot certify its own currency.

## Guard against partial files

Save each listing and private selection in a fresh file. Require the producing command to finish successfully. Before relying on the selection, check the expected coverage and row count, save a digest of the complete bytes separately and mark the copy ready. Keep an interrupted copy separate. Both inputs require a final newline. A listing or selection cut after a complete row can still parse successfully.

On resumption, supply the original trusted lowercase SHA-256 digests with `--heads-sha256` and `--checkpoints-sha256` for the corresponding inputs. A mismatch stops the check. Computing a fresh digest from a possibly truncated copy cannot establish completeness. The report identifies the exact inputs it used.

## Check separate steps of a study

Where permitted, preserve the full commit and exact path of the last complete note or receipt with the study. Identify the original input, driver and review separately if they live on other revisions. Keep one row per required file in an authorized private CSV. Use this header.

~~~csv
revision,path,blob
~~~

Use the complete lowercase 40-digit commit ID, a literal repository-relative regular file path and, when independently known, the corresponding 40-digit **Git blob ID**. The third field can be empty. Leave the trailing comma in place when omitting the ID. Use UTF-8, forward slashes and CSV quoting for commas. Use a trusted file with simple printable paths. Absolute paths, repeated paths at the same revision, colon syntax, dot components and traversal are rejected. Choose only files whose metadata may be checked. Do not list sealed outcomes to discover progress. An approved checkpoint note may suffice.

For a small practice run with the history reader itself, use a fresh private file in Bash. A locally changed script is irrelevant to this example. These commands name the committed version.

~~~bash
set -eu
umask 077
marks=$(mktemp)
revision=$(git --no-lazy-fetch --no-replace-objects rev-parse --verify 'HEAD^{commit}')
printf 'revision,path,blob\n%s,scripts/research_history.py,\n' "$revision" > "$marks"
python -IS scripts/research_history.py --heads "${heads:?set heads first}" \
    --against main --checkpoints "$marks"
~~~

If the current commit exists only locally, the last command should fail the branch support test. Use the same command with the private study selection for research. The two options are independent. A topic filter limits registered designs and review dates. It leaves the full guidance comparison and the explicit private selection intact.

- A checkpoint needs a locally known commit in the history of at least one listed tip, a regular file at that exact revision and path, a locally discoverable Git blob header and agreement with any expected blob ID. Each file can have different supporting branches. Verify that the versions belong together before combining them.
- The count of matching entries at the tips is separate. A note can be modified, replaced or removed later on a branch that still retains its historical version. Check for a newer decision, correction or stop condition. Even identical endpoints can conceal intervening changes. The private `--json` report lists the observed statuses and branch names. A missing commit, tree or blob and an unsupported revision are different problems.
- These checks inspect checkpoint metadata. They cannot detect all corruption, prove the availability of an external object behind a pointer, validate numerical work or establish authorization. Check the actual content receipt and run the specified scientific controls when authorized. Later outcomes, dependencies, related branches and local-only evidence may remain inaccessible.
- Exit 0 means the requested checks passed for the supplied inputs. Exit 1 indicates an unresolved review, design, standing edition or checkpoint. Invalid requests or input failures can exit 2. Treat any unsuccessful or incomplete run as unresolved. Unknown tips and shallow history limit negative inferences even if other tips suffice for positive checks.

When a step is unavailable, record the last verifiable unit, remaining uncertainty, evidence needed to resume and a feasible independent test. Put the critical stop and reopening condition in the handover itself when disclosure is permitted. Keep any unavailable evidence marked as such. A hash alone cannot recover a file.

[Reproduce the synthetic interruption and amendment tests](../../tests/test_research_checkpoints.py) with `python -m pytest -q tests/test_research_checkpoints.py tests/test_research_history.py`. No external data are required.
