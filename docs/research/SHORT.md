# Start with a small selection of public files

[Session brief](SESSION.md) · [Agenda](README.md) · [File list](short-session.paths) · [Continuity](CONTINUITY.md)

Use this route when a full checkout, scientific environment or Git history would consume most of a session. It supports research triage, source work and two independently checkable calculations. All tasks still depend on the session’s permissions. A source snapshot alone cannot show a live calculation, unmerged review or later correction.

## Obtain one coherent edition

Identify the upstream repository and a full commit ID through an authorized repository tool or existing checkout. Keep the chosen revision with your work. If the current revision cannot be checked, state the provenance and currency limit. Never mix files from moving branch tips.

* To read the agenda, obtain `AGENTS.md`, `scripts/research_brief.py` and all of `docs/research/`, preserving relative paths. A repository connector can supply individual files. If only a few documents are accessible, read [the agenda](README.md) and an available handover directly.
* For the field crosswalk and two executable examples below also obtain the remaining paths in [the list](short-session.paths). Each entry is a literal path from the repository root. Only `docs/research` denotes a directory. Include the [third-party notices](../../THIRD_PARTY_NOTICES.md). Use separate original sources according to their access and reuse terms.
* From an existing trusted checkout with the chosen revision locally available, the following Bash commands create a fresh directory. Review the list before use. They take only committed copies. Uncommitted drafts, private receipts and current workers stay in the original workspace.

~~~bash
rev=$(git rev-parse --verify 'HEAD^{commit}')
GIT_NO_LAZY_FETCH=1 git show "$rev:docs/research/short-session.paths"
~~~

After confirming the revision and paths, from that same shell and checkout run

~~~bash
set -euo pipefail
destination=$(mktemp -d)
GIT_NO_LAZY_FETCH=1 git show "$rev:docs/research/short-session.paths" > "$destination/SELECTED"
mapfile -t files < "$destination/SELECTED"
test "${#files[@]}" -gt 0
GIT_NO_LAZY_FETCH=1 git --literal-pathspecs archive "$rev" -- "${files[@]}" |
  tar -xf - -C "$destination"
printf '%s\n' "$rev" > "$destination/REVISION"
cd "$destination"
~~~

## Select a feasible question

Use Python 3.11 or 3.12 with its standard library. Read the instructions and [session brief](SESSION.md). Then run

~~~bash
python -IS scripts/research_brief.py --partial
python -IS scripts/research_brief.py --partial --topic tambora --plans
~~~

Use the second command with the short name of the most consequential feasible topic. `--partial` still requires a complete agenda, all handovers and valid metadata. With `--plans` the register must be present too. It reports missing direct Evidence paths and skips no identity, heading or path validation. Existing directories can be incomplete. A path marked absent may be a missing file in the export, a stale link or an unmerged study. Check the named revision and open reviews. [Study instructions](STUDIES.md) explain how to find work that exists elsewhere.

Pick one question with a realistic chance of changing a decision. The examples below can establish readiness or reveal a discrepancy. A successful replay by itself need not justify a new commit. Recheck the live agenda before choosing one.

### Challenge a field identity

Compare [row 22 of the supplied survey](../../data/audits/tambora-1815/supplied-crosswalk.csv) with [the secondary source](../../data/sources/tambora-1815/KS2014-T1.csv). At 4.46° S both entries attach 3 cm to longitudes a degree apart. A source lookup should also distinguish T83-27 from T84-27. Use the [reference key](../../data/sources/tambora-1815/source-register.csv), [decisions](../../data/audits/tambora-1815/decisions.csv) and [Tambora handover](work/tambora.md). Seek an original cruise record and ask whether its core, position and sampled horizon support the same bed. Preserve the conflict if any link remains unverified.

### Check an illustration without fitting a surface

~~~bash
python -IS benchmarks/andes_reclus_drawing.py --exact
~~~

Expect six exact contributions. [Sum each trace separately](../../data/audits/reclus-r1/volume-check/exact.csv) and confirm the two results straddle 5 km³. A useful adversarial check is to compute the area error from assuming perfect nesting. Compare that change with the difference between traces. A failure to distinguish those effects can produce a false precision claim. [Scope of the drawing test](../../data/audits/reclus-r1/volume-check/README.md)

### Audit an implication of two historical models

~~~bash
python -IS benchmarks/wrapped_angular/enco_coupling.py
~~~

Use [the four Enco thresholds](../../comparisons/wrapped-angular-covariance/enco-convex-volume/decisions.csv) to check the 100-fold contrast by hand. Take the smaller original floor at 1,000,000 km³ and subtract the larger normalized ceiling at 10,000 km³ across the two numerical settings. The forced probability exceeds 0.86519%. Then try the [strict inequality](../../comparisons/wrapped-angular-covariance/enco-convex-volume/COUPLINGS.md) just above that ratio. Equality of threshold ratios matters. This test takes the numerical inputs as given.

## Preserve progress

Follow the [scientific workflow](WORKFLOW.md). Record the question, inputs and source locators, assumptions, check, strongest counterexample, remaining uncertainty and next decision. Anchor any change to the inspected revision and the evidence you actually examined. Preserve it in the relevant study and [topic handover](README.md#maintain-the-agenda) or a patch against the known base if the session can only stage work. Reconcile with current upstream before integration. Never stage a partial export as a replacement repository. An absence in the export gives no reason to delete an upstream file.

Use a full checkout to run the normal strict brief, navigation, affected tests and [release checks](../maintenance/README.md) before publication. If that is unavailable, report which checks remain and where the work is recoverable. The [export test](../../tests/test_research_brief.py) exercises the listed files in isolation. Keep that test and the selection aligned when changing these examples.
