# Recovering a proposed field reconstruction

A list of completed jobs cannot reveal a missing job. Compare the **intended editions** in [the roster](field-candidates.json) with the available results. The roster concerns specific development fits already selected for testing. It has no role in scheduling, ranking new investigations or accepting observations into the catalogue.

First check the [current agenda](README.md), relevant audit, active work, reviews and [released cases](../../eruptions/README.md). A later or superseding release may have settled a question. Reproduce a historical analysis only when the answer matters. Follow [separate procedures](CONTINUITY.md#which-calculation-is-being-recovered) for protected trials. Never point this check at private trial storage.

## Why check from the roster?

After a handover the planned reconstruction of Fuji S-22 had no matching output. One surviving directory with the correct eruption name contained a 128-site fit. A reference job used an earlier 110-site edition. The revised table had **134** sites. Comparing the input and inventory hashes excluded the 128-site result even though the model version, case name and solver agreed. The revised case was prepared separately. Its first partial files still could not count as a completed fit.

The first roster was reconstructed after this incident, including already existing results. It records recovery targets and makes no claim of prospective registration. It covers three [Fuji surveys](../../data/sources/fuji-holocene/README.md) and three [Crater Peak eruptions](../../data/audits/spurr-1992/README.md). The Fuji cases have different layer identifiers and numbers of sites. Crater Peak uses the [outer validation design](../../data/audits/spurr-1992/FORECAST-PLAN.md) and falls back to crosswind-polar after the geometry check. The same eruption name or a plausible volume would miss these distinctions.

The [St Vincent U1 and U2 surveys](../../data/audits/soufriere-st-vincent-2021/README.md) illustrate a different convention. For each, one CSV supplies the accepted observations and the model inputs. The roster records `shared_csv` explicitly. The two surveys use different files. Neither represents a complete sequence. The [separate alternatives](../../data/audits/soufriere-st-vincent-2021/PROTOCOL.md) need their own receipts.

At [Chaitén](../../data/audits/chaiten-2008/README.md) two different editions have 330 sites. The present target retains Chumildén and one 3 cm bed at Lago Teo. The independent β experiment adds two inferred minima to the 328-site survey. Check the last two evidence identifiers as well as the digest. Keep both earlier fields for the registered comparisons. A match to the roster by itself does not admit any of these candidates to the catalogue.

For [Aniakchak 1931](../../data/audits/aniakchak-1931/README.md), the 37-site reconstruction covers the opening T1 fall. Six mapped incomplete beds enter the fit at their recorded minima, with the qualifiers preserved for scoring. Seven ranges retain their endpoints. The separate [sensitivity study](../../data/audits/aniakchak-1931/PROTOCOL.md) has a different checkpoint format and its own comparison rules. Verify the full principal packet here, then check the study separately.

The [published Aniakchak edition](../../eruptions/aniakchak-1931-t1/README.md) uses the same field register with updated relief and coverage wording. Check its [release comparison](../../data/audits/aniakchak-1931/reconstruction/README.md) before rebuilding the historical development fit.

## Check available evidence

**Check the scope first.** None of the [three reduced packets](SHORT.md#pick-the-smallest-useful-handover) supports this check. The expanded packet includes a roster for identifying editions. It omits the reader and many inputs. The agenda and methods packets omit the roster too. Missing files there cannot establish a missing study or justify a refit. Use `python -IS scripts/research_brief.py --available` for other tests.

With a **complete checkout or full source export**, the input check needs only standard Python. From its root run

~~~sh
python -IS benchmarks/field_candidates.py
~~~

This verifies hashes of the input, audit, site inventory and any separate reported table. It checks unique evidence IDs and counts, and if there are two tables, identical site order. It checks the selected evidence version in this checkout. The fit receipt binds the fitting CSV and site inventory. Those hashes cannot prove which reported CSV or audit a historical run used if an edit left both fitted inputs unchanged. It does not look for any results. Each roster entry contains the proposed registry row, the **input revision** that holds its evidence, the separate model **revision**, the numerical backend, expected mode and applicable validation digest. Consult the [source audit workflow](WORKFLOW.md) before interpreting the numbers.

Run `--results` from the current checkout, outside the historical model environment. A historical checker can miss a conflict between a receipt and the fitted object. The current reader checks that both the fit and volume verification modules come from this checkout.

Inspect a quiescent directory. On POSIX the reader tries to take a shared lock when a publication lock exists. It leaves an archive with no lock untouched. The lock file persists after use. Its presence says nothing about liveness. The reader also compares fit receipts before and after validation. Neither measure can detect all concurrent changes, particularly a directory replacement, nonparticipating copier or a live calculation yet to publish. A verified older release can coexist with an ongoing run. Check ownership before any write.

To inspect compatible results, activate the [tested environment](SESSION.md#start-from-what-is-actually-available). Supply only authorized directories that store one subdirectory per case, each named by its slug. For example, if two such locations exist, use

~~~sh
python -m benchmarks.field_candidates --results results/first --results results/second
~~~

| Report | Action |
|---|---|
| Absent in supplied roots | Check active work, other authorized stores, open branches and publication history. The directory search cannot establish that a job never ran. |
| Directory without a completed receipt | Check for a writer. A fit can spend hours integrating after its posterior first appears. A partial folder is insufficient to claim recovery. |
| Different receipt or verification failure | Preserve the copy. Identify which evidence, solver, version, masks or artifact differs before deciding whether an older result still answers its original question. |
| Multiple candidates | Reconcile versions and owners. The reader never chooses by modification time. For a resolved comparison select the matching root explicitly. |
| Verified | The selected [fit checks](../../src/empirical_isopach/models/wrapped_angular/report.py) match the recorded identity and site count. [Volume checks](../../src/empirical_isopach/thickness_area/estimates.py) also match the fit and current volume algorithm. A change in that algorithm can prevent verification of an older result. |

Add `--case fuji-s22` to select one case or `--require-all` to return a failure unless every selected packet verifies once. Without that flag, partial results are an inventory. This reader cannot establish source correctness, model calibration, convergence or completeness of a [publication](../maintenance/README.md). Review those separately. The [standard status command](../../benchmarks/research_status.py) still checks accepted releases.

## Restore a single case without changing the catalogue

This example restores the 134-site Fuji input. Confirm the revision in the roster before adapting it. Use a trusted checkout with Git history and the numerical environment. The commands first create a new private scratch directory and copy just this case's four checked files and registry. Extract only the specified model source from Git. Stop if any step fails. A scratch directory must be new for staging, and the model revision must be available locally.

~~~sh
set -e
root="$PWD"
case_id=fuji-s22
model=5570b366e13399526e18171dbd93b0278c415418
mkdir -p results
work=$(mktemp -d "$root/results/field.XXXXXXXX")
stage="$work/model"
git cat-file -e "$model^{commit}"
python -IS benchmarks/field_candidates.py --case "$case_id" --stage "$stage"
git archive -o "$work/source.tar" "$model" -- src
tar -xf "$work/source.tar" -C "$stage"
(
  cd "$stage"
  export PYTHONPATH="$stage:$root"
  python -m benchmarks.field_candidates --case "$case_id" --preflight
)
~~~

The preflight checks which package and data were imported, model fingerprint, evidence and observation reader, geometry and special mask plan where applicable. The procedure was tested from fresh directories for S-22 and June 1992. The second case uses `spurr-1992-june` with model `eac7e25fa09a038c9b7de3e3140a0d7103090acc`. Fitting may take much longer. An early stop can leave no reusable result. If a run exceeds the available session, first pursue a bounded source check or a completed study awaiting independent review.

Only for an authorized, unclaimed fit that fits the available budget, continue in the same shell. This example uses the accelerated setting in the initial roster.

~~~sh
(
  cd "$stage"
  export PYTHONPATH="$stage:$root"
  python -m src.empirical_isopach.cli fit "$case_id" --numerics accelerated \
    --output "$work/fits/$case_id"
)
python -m benchmarks.field_candidates --case "$case_id" --results "$work/fits" --require-all
~~~

For an already completed matching fit, check its receipt before considering `--resume`. That flag reuses completed compatible products. It cannot reliably recover an interrupted calculation midway through integration. Never restart over a disputed or active directory.

## Maintain the roster

Before starting related case fits, identify the expected cases and exact inputs independently of result directories. A study with its own complete registered roster should use that study's reader. For this roster, generate the proposed row from the survey audit, check it against the reported and fitted observations and the site inventory and preserve a full Git revision of the evidence. Derive the expected model fingerprint, effective continuation and any special mask digest from the intended source before fitting. Record numerical settings and alternatives in the case's protocol. Keep protected designs separate.

When the case is accepted or superseded, link its outcome and exact edition in the topic handover. Retain this roster at the cited old revision when retiring or replacing entries. Review [the roster tests](../../tests/test_field_candidates.py) alongside the change. Keep the distinction between a proposed fit and a released reconstruction explicit.
