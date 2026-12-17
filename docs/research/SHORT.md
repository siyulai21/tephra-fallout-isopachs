# Start with a small selection of public files

[Session brief](SESSION.md) · [Research plan](PLAN.md) · [Agenda](README.md) · [File list](short-session.paths) · [Continuity](CONTINUITY.md)

For a separate [independent reading](REVIEW.md), supply the question and permitted evidence alone with the applicable instructions. Before the director opens any general selection, check [open independent readings](SESSION.md#open-first-readings) in the verified edition. Every general selection below can reveal expected results. An earlier edition may lack this list.

Use this route when a full checkout, scientific environment or Git history would consume most of a session. It supports research triage, source work and independently checkable calculations. All tasks still depend on the session’s permissions. A source snapshot alone cannot show a live calculation, unmerged review or later correction. Where authorized, [verify any separately retained handover](CONTINUITY.md#check-a-separately-retained-handover). The public packet and search leave private work outside their checks.

After checking the handover's independent digest, run `python -IS scripts/research_brief.py --check-register` before selecting studies. It compares the entire register with the agenda. A reduced copy can still support independent work after a mismatch. Read [the recovery steps](CHECKPOINTS.md) before relying on a particular revision. The optional Git history commands there require a checkout with the history tools.

## Pick the smallest useful handover

| Selection | First check with standard Python | What else is needed |
|---|---|---|
| `--agenda-only` | `python -IS scripts/research_brief.py --partial --plans` and the [three-site example](#a-three-site-calculation-with-no-case-files) | Obtain linked evidence and larger proofs separately. |
| `--methods` | Agenda plus the [contour comparison](#check-what-a-perfect-isopach-can-hide), [joint report calculations](#check-a-named-pattern-against-the-survey-count), [sensor comparison](#check-what-a-correct-volume-can-hide) with [area costs](#choose-the-cost-before-combining-levels), [uncertain targets](#check-the-same-change-in-two-test-sets), [survey reporting](#distinguish-an-unvisited-site-from-a-missing-result) and [paired visits](#test-what-a-second-visit-reveals) | Omits field examples, raw simulation draws and figures. |
| Default expanded selection | All the above plus the field examples below | The historical observations and derived records have source and reuse terms. |
| Full repository | Use the [session checks](SESSION.md) without `--partial` | Study branches, live reviews and restricted sources may still be absent. |

Use `MANIFEST.json` to identify the actual contents of a packet. Every selection includes the larger list for reference. Only the expanded selection includes the candidate roster, and none of the three includes all inputs for the [field check](FIELDS.md). Some handovers also give commands for a complete checkout. Check the files named by a command before relying on it in an export.

## Obtain one coherent edition

Identify the upstream repository and a full commit ID through an authorized repository tool or existing checkout. Keep the chosen revision with your work. If the current revision cannot be checked, state the provenance and currency limit. Never mix files from moving branch tips.

* To read the agenda, obtain `AGENTS.md`, `scripts/research_brief.py` and all of `docs/research/`, preserving relative paths. A repository connector can supply individual files. If only a few documents are accessible, read [the agenda](README.md) and an available handover directly.
* For the field crosswalk and executable examples below also obtain the remaining paths in [the list](short-session.paths). Each entry is a literal path from the repository root. No entry expands a directory. Include the [third-party notices](../../THIRD_PARTY_NOTICES.md). Use separate original sources according to their access and reuse terms.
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

## Build or verify a handover

The [packet tool](../../scripts/research_packet.py) is an optional way to take that selection to a machine without Git. Start with a trusted local checkout, Python 3.11 or 3.12 and Git supporting `--no-lazy-fetch`. Read the selection as above. With the chosen full commit in `rev`, use a new filename.

~~~bash
folder=$(mktemp -d)
file="$folder/tephra-$rev.zip"
python -IS scripts/research_packet.py --build "$file" --revision "$rev"
python -IS scripts/research_packet.py --verify "$file" --revision "$rev"
~~~

To carry the agenda plus the mathematical notes, their programs and the artificial sensor, area and survey checks, add `--methods` to both commands. The file paths are explicit in the reader. This version omits field inputs and the field crosswalk. Review all the selected text, including the agenda and notices, before any transfer.

**For an agenda without the worked examples**, add `--agenda-only` to both commands. This smaller selection contains standing instructions, topic handovers, the register, the Python readers, the full file list for reference and project credits. It omits benchmark programs, case inputs, fit records and the candidate inventory. It still contains scientific writing and references. Review the contents for the intended use. Inspect `MANIFEST.json` for the actual selection. `--sha256` alone verifies either version against the expected digest.

The complete list can name up to 160 paths. File limits are 512 KiB per selected source and 2 MiB for the entire archive including receipts. For a newer selection use its matching trusted reader. An older reader may reject unfamiliar paths or a longer list.

Both commands print the revision and SHA-256. Preserve the digest separately with the handover. The tool reads ordinary text blobs from the selected commit. It disables lazy fetching, ignores Git replacement objects and uncommitted changes, checks each object ID, and records the source paths, modes, sizes and hashes in `MANIFEST.json`. It writes an uncompressed ZIP in fixed order with a placeholder date. The commit identifies the edition. The archive contains no Git history, private working files, live calculation state or permission to use an external source. Review selected content and access terms before any transfer. A complete export is for local use by authorized researchers.

On the receiving side, obtain a **trusted digest independently** of the archive. For example, enter the received filename in `file` and that digest in `expected`. With a trusted copy of the tool use `python -IS scripts/research_packet.py --verify "$file" --sha256 "$expected"`. Alternatively, in a fresh directory with a trusted archive source, run

~~~bash
set -eu
python -IS - "$file" "$expected" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
if sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit("Handover checksum mismatch")
PY
destination=$(mktemp -d)
python -IS -m zipfile -e "$file" "$destination"
cd "$destination"
cat REVISION
~~~

A hash checks agreement with known bytes. A hash supplied by the same unknown sender cannot authenticate the code or a Git revision. With a trusted copy of the repository, the `--revision` check rebuilds the full ZIP for comparison. Use the builder from that edition. If an environment cannot run a suitable Git, use the literal files from the authorized repository connector instead. Do not execute an unverified attachment. Read `START-HERE.txt` and consult the [live agenda](README.md) at the latest accessible revision before choosing work.

If picking up a previously extracted copy, compare it with the trusted archive before relying on any old run. With the matching trusted reader use

~~~sh
python -IS scripts/research_packet.py --verify "$file" --sha256 "$expected" --directory "$destination"
~~~

Use absolute paths when the working directory has changed. The tool checks the ZIP digest first and compares the bytes of **every selected file and receipt** with its counterpart in a quiet directory. It stops on missing or edited files and refuses symbolic links in their relative paths. It leaves drafts alone and does not discover extra files, check the installed environment, authenticate a sender or assess whether code is safe. Prefer a fresh extraction for computation. Preserve edits separately and review any differences before relying on them.

With this version of `research_packet.py`, exit 0 means the requested checks completed without a reported difference. Exit 1 from `--compare-to` or `--compare-packet` means a completed comparison found differences. Read the final summary and check both scopes. Exit 2 signals a usage, input or verification error. Older readers may exit 1 on a damaged file. Treat a traceback, interrupted output, or missing comparison summary as an incomplete check, even if a packet hash appeared first.

A packet check and a [private handover check](CONTINUITY.md#check-a-separately-retained-handover) answer different questions. A damaged result outside the selection can leave the packet check green. Keep the last trusted revision and the latest authorized private receipt separately. Check both before using a result that depends on both. An old collection checked against its own old receipt can match perfectly after an accidental rollback.

## Select a feasible question

Use Python 3.11 or 3.12 with its standard library. Read the instructions and [session brief](SESSION.md). Then run

~~~bash
python -IS scripts/research_brief.py --partial
python -IS scripts/research_brief.py --available
python -IS scripts/research_brief.py --partial --topic tambora --plans
~~~

A reduced copy cannot show work retained privately elsewhere. If you have access to authorized local notes, [check them separately](CONTINUITY.md#when-a-result-stays-local) before repeating an investigation. Keep them outside the public packet.

When expected gaps make the full list hard to read, try `python -IS scripts/research_brief.py --triage --topic volume`. Omit `--topic volume` for all topics. The compact view requires a matching complete register receipt. It keeps each checkpoint and opening action and counts missing direct paths. For one topic, the numbers beside design titles are [CSV line numbers](study-register.csv) in this edition. A study with two registered revisions at one path has two entries. A match is local to that design file.

Read the full topic before deciding. Designs cited by exact registered links from the handover but filed elsewhere are counted separately. The summary cannot tell which are required amendments. Check them in context. Absence from a selection says nothing about availability elsewhere. When a reader predates this command, use the three commands above.

The `--available` command checks for the listed files of each example in this guide, in agenda order. It checks every program in [the expanded selection](short-session.paths). One, `ordinal_audit`, serves as an import in this selection. It only appears as an independent command with its separate archive and four tables present. A complete checkout has many other experiments. Presence alone cannot establish whether a command works, whether its inputs are intact or whether anyone has tried the next scientific test. Read the study and check the edition before running any command.

An empty example list still leaves the [scientific agenda](README.md). Read **Next test** and **Decision** in a promising handover. Look for a claim you can challenge without data that are missing. For instance, if a [survey calculation](work/volume.md) assumes independent visits, derive the probability of a route with no reports when visits are shared. Keep marginal effort fixed. Check whether the distinction affects the scientific choice. First look for a previous answer, including authorized local work. A counterexample can settle whether a ranking follows from the assumptions. It cannot tell you which survey mechanism held at an eruption.

Follow the section link below the command for the assumptions, checks and follow-up question. To find related work, search a displayed phrase or method name with `python -IS scripts/research_brief.py --partial --find "named subset"` or `python -IS scripts/research_brief.py --partial --find report_selection`. Both find the same example even in an agenda without the program. The index includes selected concepts such as `conditional independence`, `same counts`, `count distribution` and `asymmetric loss`. It does not search method text or study results. Read the topic before undertaking the test and add `--plans` to its command to check related designs.

If an important design is missing, first check the register and its immutable link. If that evidence cannot be reached, choose the most useful local question and identify what would change the decision. The [three-site calculation](#a-three-site-calculation-with-no-case-files) fits even the agenda alone.

Use `--partial --topic tambora --plans` with the short name of the most consequential feasible topic in place of `tambora`. `--partial` still requires a complete agenda, all handovers and valid metadata. With `--plans` the register must be present too. It reports missing direct Evidence paths and lists other missing local links by section. The focused plan list includes explicitly cited registered editions filed elsewhere, even when the handover’s own plans are present. Check the status of each required amendment before evaluating a claim. Existing directories can be incomplete. A path marked absent may be a missing file in the export, a stale link or an unmerged study. Check the named revision and open reviews. [Study instructions](STUDIES.md) explain how to find work that exists elsewhere.

If you also have an authorized copy of registered designs, check the required topic with `python -IS scripts/research_designs.py --topic numerics --verify FOLDER`. Replace `numerics` and `FOLDER` with your topic and the path to the separate copy. Follow the [recovery instructions](STUDIES.md#recover-a-registered-design-without-its-branch). The agenda includes this checker. It does not bundle that collection or establish when the designs were first used.

Search across topics with `python -IS scripts/research_brief.py --partial --find PHRASE` even when a topic has no registered work. The identifier alone may miss related analyses under a different name. See [how to check study status](STUDIES.md).

### When only the agenda is available

Read the decision rule in a high-priority handover. Ask which parts are consequences of the stated assumptions alone. Try constructing two small populations with identical reported summaries and different answers to the proposed question. Alternatively derive a bound that rules out one interpretation. State the observation law, exact conditioning, target, units, admissible assumptions and a counterexample that would disprove the claim. Use synthetic inputs, preserve a small exact calculation and check it independently. Label a constructed example as such. A counterexample to a general inference cannot show which process produced a real deposit.

Preserve any result in an authorized location with its starting revision, tested assumptions and first check that would need new evidence. Record which missing inputs matter. If even a design decision requires evidence that is absent, choose another problem. A fresh checkout should not need the previous author's private files to select useful work.

### A three-site calculation with no case files

A survey reports whether a thickness exceeds a chosen threshold. Can a model reproduce every one- and two-site distribution and still get the probability of all three exceedances wrong? Here is a test using invented sites. Give the first two sites independent fair binary states. The third records whether those states differ, or under a rival law whether they agree. Each observed state is flipped independently with probability 1/4. Keep every latent combination equally weighted within each law.

~~~sh
python -IS - <<'PY'
from fractions import Fraction
from itertools import combinations, product

for change in (0, 1):
    paths = []
    for a, b in product(range(2), repeat=2):
        state = (a, b, a ^ b ^ change)
        for errors in product(range(4), repeat=3):
            paths.append(tuple(s ^ (e == 0) for s, e in zip(state, errors)))
    for i, j in combinations(range(3), 2):
        for x, y in product(range(2), repeat=2):
            if sum((p[i], p[j]) == (x, y) for p in paths) * 4 != len(paths):
                raise ValueError("The reported pairs differ")
    print(Fraction(paths.count((1, 1, 1)), len(paths)))
PY
~~~

The two answers are `7/64` and `9/64`. Multiplying the three marginal probabilities gives `8/64`. Each pair looks independent under either law. **Reproduction check.** Replace a binary state by the sign of a continuous log thickness deviation. Identify which extra assumption makes multiplication valid and which conditional information is shared. The [continuous check and sharp bounds](../methods/joint-reports.md) already cover this in the methods and expanded selections. The example supplies no probability for a real deposit.

**Shared errors.** Keep the error variance fixed while varying the fraction common to all sites. The [worked comparison](../methods/joint-reports.md#what-if-reporting-errors-share-a-component) shows which pair distributions still agree and how different thresholds affect the conclusion. A possible extension is to design repeat observations that separate an instrument effect from a shared component of the field. Specify what can vary between readings. Search for work on conditional independence and common errors first.

### When the worked examples are available

Treat each listed command as a reproduction check. A proposed extension is a question to investigate after checking for subsequent work. Its presence here does not establish novelty. A successful replay by itself need not justify a new commit. Recheck the live agenda and prioritize the question most likely to change a decision.

### Check a named pattern against the survey count

Both commands work in the **methods** and **expanded** selections. The agenda alone contains the three-site calculation above.

~~~bash
python -IS benchmarks/report_moments.py
python -IS benchmarks/report_selection.py
~~~

The first gives sharp bounds under a stated reporting law. A common unobserved magnitude can invalidate the conditional independence premise. The second shows that a named seven-site pattern can become more likely while seven or more discrepancies anywhere become less likely. Agreement of every six-site law can allow this. Matching all seven-site laws forces the same direction for fixed targets. See [joint observations](../methods/joint-reports.md) and [selection](../methods/report-selection.md).

In the second command, `conditional` means all seven named sites disagree given agreement at site 8. The final column counts at least seven discrepancies given exactly four **raw negative signs** among the eight readings. A negative sign places a reading below 1 cm. A discrepancy puts a reading on the opposite side of the threshold from its prediction. Both calculations use all eight reports.

The refitting question led to the next calculation. Identify which probabilities concern fixed visits, which require a selection model and which records could settle that distinction. A counterexample built after reviewing field discrepancies cannot estimate their probability. Keep prior exposure in the handover.

### Check predictions trained on other stations

Use both scripts with the methods or expanded selection. Before comparing probabilities, specify whether the event involves a single held group or a count over several refits.

~~~sh
python -IS benchmarks/report_refitting.py
python -IS benchmarks/report_extension.py
~~~

In the [eight-site example](../methods/report-refitting.md), every prediction excludes its own observation. For the partner rule check the signed coefficients −2, 18 and 2. For the row `same counts`, reproduce why even the complete count distribution can miss a change in the named pattern. The [regional costs check](../methods/report-refitting.md#what-survives-regional-weighting) uses the same predictions. Reproduce the slopes −4, 0 and 4 for a loss of at least 11 before changing the forecasting rule.

In the [extension test](../methods/report-extension.md), verify why extending the example to 51 interchangeable reports preserves every unique majority prediction while a 50-report extension need not. These numbers apply only to the invented probabilities. For a new test choose an asymmetric loss before fitting. Check the value at each conditional tie and both one-sided limits. Name the evidence needed to justify the loss and the symmetry assumption.

### Check the same change in two test sets

~~~bash
python -IS benchmarks/target_robustness.py
python -IS benchmarks/target_tradeoffs.py
~~~

With the two artificial depths, one common multiplier can tie the forecasts. Separate multipliers within a factor of two give products from 1/4 to 4, with values below one favouring the later forecast. In the second example a single site suffices for each sample considered separately. The same intervention must change both sites to work in both samples. See [the derivation and input rules](../methods/target-robustness.md).

The second program tests [opposing corrections](../methods/target-tradeoffs.md). At one station, switching from forecast 1 to 2 in one test and from 2 to 1 in the other gives exactly one shared tie, at √2. Check the squared multiplier 2 and the 948 exhaustive decisions. To extend this example, constrain two stations to the same conversion factor. Does the independent replacement count still have an interpretation?

A short extension is to construct a case in which one site belongs to just one sample and deleting another site helps only one forecast. Check all subsets by hand. Decide whether one common bound, one common scale or one shared site list is defensible. Only a full checkout includes the paired bed predictions for a field comparison.

### Check what a correct volume can hide

In the artificial saturation study the field, 96 stations, noisy readings and just one transport law are fixed within a comparison. The [test plan](../../comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md) followed the original challenge. The split into two regions for scoring absolute errors was chosen after the new fits. Predict which policy should minimize global error and which should minimize the sum of absolute errors inside and outside the last station radius.

~~~bash
python -IS benchmarks/wrapped_angular/instrument_audit.py
~~~

Look for twelve improvements over capped points, five changes of sign between 1 cm grids and a [diffuse deposit](../../comparisons/wrapped-angular-covariance/calibration/instrument/README.md) with 1.03% total error but 87.02% summed regional error. Explain the sign reversal against uncapped readings when the diffuse field is omitted. The two CSVs suffice for this check. The image, raw simulations and full replay are in the complete repository. Distinguish this reporting mechanism from erosion or incomplete excavation.

A [follow-up](../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/REPLAY.md#a-short-independent-check) checked the comparison over sixteen new shifts. With the extra 11.4 MB archive and four tables available, run `python -IS benchmarks/wrapped_angular/ordinal_audit.py` from a complete checkout. Old and new grids use different point designs. The standard short selections omit this archive and the four score tables. Do not infer grid stability by repeating only the original two-table check.

### Choose the cost before combining levels

The methods and expanded selections include exact areas at four thicknesses for the three fitted policies and all 18 grids. Check whether weighting every contour equally and pooling all areas give the same ordering.

~~~sh
python -IS benchmarks/wrapped_angular/lattice_loss.py
~~~

On the fine grid, expect changes in overlap of +0.011972 for equal weights, +0.011646 after pooling cases within each level and −0.008766 after pooling across levels. Check how narrowing the comparison to 32 cm changes the cost of a false alarm that would erase the gain. Use `--detail` for individual cases and [the analysis](../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/LOSS.md) for effects of reweighting. The integer table preserves the areas but discards the locations. Only a full checkout supports `--verify-archive` without adding files.

Add `--spatial` to compute bounds on the effect of a spatial price from the same small table. With fixed shape and layout frequencies, case-specific penalties and no location information, expect limits of approximately 1.11709 and 2.07499 for the first price ratio permitting a tie on a new grid pair. Explain why those limits alone cannot resolve the comparison at twice the price. The actual test with station positions and a single map requires the full scientific checkout.

### Check what a perfect isopach can hide

~~~sh
python -IS benchmarks/contour_error.py
python -IS benchmarks/contour_check.py
~~~

The first command constructs three smooth radial maps with the same peak and total. The second independently checks the main comparison. One forecast has perfect overlap at 1, 2 and 4 cm yet about 6.82 times the spatial error of a competitor that loses at each level. Use [the signed volumes by region](../methods/footprint-error.md) and [the missing ends of the thickness range](../methods/footprint-limits.md) to check what extra evidence the scores need. The figure, plotting software and test suite require a full checkout.

To find the entire error range from a [pair of contour maps](../methods/paired-isopachs.md), run

~~~sh
python -IS benchmarks/paired_isopachs.py
python -IS benchmarks/paired_check.py --quick
~~~

The two three-cell overlays have identical volumes, areas and overlap scores at both measured levels. Their possible spatial errors span `(0, 1/3]` and `(1/6, 1/2)`. Check the role of a finite cap and of variation inside pixels. Without `--quick` the independent program compares all 54,236 calls.

### Move the footprint while retaining every coarse knot

~~~sh
python -IS benchmarks/nested_isopachs.py
~~~

On [two nested polar grids](../methods/nested-isopachs.md), the entire area curve agrees. Check that a footprint covering a quarter of the disk can share as little as `3/2701` of the union with its counterpart. Identify which angular midpoints are new. Explain why a change in the absolute tolerance on area cannot catch this displacement. The note includes a general bound, a proof for fixed area and a case where a flat maximum changes the conclusion. The figure and plotting code are in the full checkout.

### Measure a patch missed by angular sampling

~~~sh
python -IS benchmarks/polar_area.py
~~~

On an [artificial polar grid](../methods/polar-area.md), the four sampled directions in each angular interval miss a small patch on both the fine grid and a coarser subset. Verify that its true area on the coarser surface is double the fine area. Both differences exceed 5%. Only one exceeds a square unit. Explain why scaling all radii changes just one decision.

Before applying this calculation to a new grid, check its projection, interpolation coordinates and threshold convention. Try a flat grid at a rounded log level. Which change affects the occupied area and which affects only the area exactly tied to the level? Record any unresolved equality.

### Test how the source of information changes with a free parameter

~~~bash
python -IS benchmarks/wrapped_angular/volume_detection.py
~~~

This rebuilds six tables using only the [fixed synthetic fields](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/fields.csv), including 576 station contributions and 54 amplitude shifts. Follow the [information study](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/README.md). On layout 72437, truth 0, mask `all`, divide the `binary` column by `reported`. In [the fixed comparison](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/coverage.csv) the fraction is about 0.626. In [the comparison allowing different fitted amplitudes](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/profiled.csv) it is about 0.253. Explain why minimizing the two losses separately need not give the detection fraction at a single shared amplitude. For a second check, subtract the separately optimized `inner` and `outer` reported losses from their jointly optimized `all` value. The remaining 0.83818 matches the [shared scale across regions](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/information/common.csv). The units are expected log likelihood ratios, not ash mass or observed frequency.

### Distinguish an unvisited site from a missing result

~~~sh
python -IS benchmarks/wrapped_angular/volume_effort.py --controls
python -IS benchmarks/wrapped_angular/volume_effort.py
~~~

The first uses the two Python programs alone. A manufactured study has two local minima. Confirm that the better one is near a shift of 4.8566 noise standard deviations. The second also requires the [exposed synthetic fields](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/fields.csv) and [survey design](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/PLAN.md). It verifies 270 surveys, 90 gains, 360 pairs and 72 checks of possible reporting rates. [Findings and limitations](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/README.md). The full checkout adds the image and a separate numerical integration.

For a short independent check use [the scores](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/surveys.csv) at layout 72437, truth 1 and mask `all`. Compare the `minimum` column. Why do `complete` and `omitted` agree exactly while `visits` and `sparse` differ by 0.08588 nats? The latter pair has the same expected number of measured depths. Name the possible causes of a blank under each rule. Then decide which claims would survive if the chance of a visit depended on the outcome at the previous station. Check [current work](work/volume.md) before designing a new experiment.

### Test what a second visit reveals

Suppose a crew searches each of two sites with probability one half. It reports every depth above the threshold. Nothing tells you whether a blank site was searched. If the other site supplied a measurement, when would the blank be evidence of a non-detection?

~~~sh
python -IS benchmarks/paired_visits.py
python -IS benchmarks/paired_certificate.py
python -IS benchmarks/visit_order.py 2/3 7/18 1/2
python -IS benchmarks/visit_order.py 2/3 7/18 14/27
python -IS benchmarks/visit_order.py --examples
~~~

Use the [two-site comparison](../methods/paired-visits.md). Compare the rows for independent visits and for visiting both or neither. Predict the sign of A minus B if you also recorded which sites the crew visited. The second command checks that the preference changes exactly once as the chance of visiting both rises from zero to one half. The shift is chosen before any report and can have more than one optimum.

Try the [general rule](../methods/visit-order.md) even with just `visit_order.py`. Keep each visit chance at two thirds. The next two commands start from the same joint probability of 7/18. Why does 14/27 guarantee greater expected separation for unequal matching shifts, while 1/2 need not? Which comparison concerns two search schedules **within** one pair of sites and which compares two **different** pairs? The final command needs all three scripts. It bounds the minima for four examples without scientific packages. Look up [the open question](work/volume.md) before proposing a new survey design.

### Field examples in the expanded selection

These checks ship with the default larger selection. Most use case records. The final example tests a synthetic volume calculation and needs only its own program. The agenda and methods selections omit these programs.

### Check a claim about the Calbuco deposit

Use `python -IS scripts/research_brief.py --partial --topic andes --plans`. Read the [evidence review](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md), [source receipt](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md) and [experimental design](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/PLAN.md). In the [historical results](../../data/audits/calbuco-2015/wrapped-sensitivity.csv), compare `median_map_km3` for `include-flagged-ones` and `principal`. The ratio minus one is about +41.61%. Both additional reports were entered at 1 cm, while the source says less than 1 cm. Identify which planned comparison estimates the effect of adding two *upper limits* instead. Check whether the survey geometry changes too.

~~~sh
python -IS benchmarks/calbuco_signed_results.py --tables-only
~~~

Search `python -IS scripts/research_brief.py --partial --find Cz.19` or use `CAL022`. The aliases cover the ten entries in this design. Check the [decision ledger](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/decisions.csv) for the row identifier and any qualifiers before joining to the station predictions. Preserve leading zeros. The index cannot find every station in the ledger.

Use the [station predictions](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/probes.csv) and [six completed fits](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/README.md). Require eight directed contrasts, 30 annuli and 60 probe records. Compare `signed` with `extra` and explain why that −0.08343% change and the earlier +41.61% test cannot identify the effect of one station. The text packet omits the figure. Read `probes.csv` for the same values. A fresh `--write-new NEW_DIRECTORY` without `--tables-only` can regenerate the illustration and tables outside the packet.

This arithmetic can expose a mistaken claim even when fitting is unavailable. It cannot validate transcription from an original workbook. Use the separate [source verification](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md) from a full checkout for that question. The packet contains derived evidence and attribution. Obtain any original workbooks separately under their access terms.

### Trace a change in the training data

Run a check against the [original Tambora table](../../data/inputs/tambora-supplied-observations.csv), the [released splits](../../eruptions/tambora/results/wrapped-angular-covariance/partitions.json) and the [fold experiment](../../comparisons/wrapped-angular-covariance/fold-independence/README.md).

~~~bash
python -IS benchmarks/wrapped_angular/holdout_receipts.py --tambora
~~~

Lines 28 and 29 are marked pseudo. The 26 accepted reports each had three individual interventions with no change to a split. In a separate constructed example, treating both lines 5 and 6 as upper limits halves the buffer to 40.293069 km. Line 4 then enters the training set for geographic block 2. Check the six test line numbers in the archived block. Would the instrument or the outcome of a visit determine the report type in your proposed survey? The example checks the archived evidence for one case. Recomputing distances or changing a rule needs the full study checkout.

### Identify the section that controls an angular gap

Use the [Aniakchak T1 reports](../../data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv), [station bearings](../../data/audits/aniakchak-1931/ash/sites.csv) and [counts from the full enumeration](../../data/audits/aniakchak-1931/ash/deletions.csv). Before running the check, predict which of the five thin ash assignments could change the angular gap if its attribution were revised.

~~~bash
python -IS benchmarks/aniakchak_1931_arcs.py
~~~

From the [eight possible arcs](../../data/audits/aniakchak-1931/ash/ARCS.md), verify why all 98 five-site omissions opening a gap at least this wide remove AC-05. Only six match the observation classes. These counts use retained endpoints. Both the fit coordinates and spherical bearings give the same sets. Which missing evidence would test bed identity separately from its location?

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

### Check whether two reported volume summaries can coexist

~~~sh
python -IS benchmarks/wrapped_angular/enco_quantile_share.py
~~~

The [sharp bounds](../../comparisons/wrapped-angular-covariance/enco-quantile-share/README.md) assume the same volume distribution for both numbers and a known lower bound on an independent Gaussian log-amplitude. Reproduce the rejection at a hypothetical mean of 0.50 km³ and a 97.5th percentile of 10 km³. A tangent bounds ψ below 0.48 everywhere, while that pair requires at least 0.50. As a counterexample set the independent log standard deviation to zero. Give probability 0.95 to zero volume and the rest to 10 km³. Check the lower generalized inverse and the mean by hand. The apparent contradiction depends on the amplitude premise. In a real application check it separately for every mixture component.

## Bring a partial contribution back

Keep the original packet and its digest separately from the working copy. Leave a result that can survive a lost conversation. A short study note or a patch with these details is enough.

| Include | Enough for another researcher to act |
|---|---|
| Scope | Topic, exact starting revision (or uncertain origin), question, quantity and prior exposure to the answers. |
| Evidence | Which original files and editions were used, with hashes for anything outside the packet. Name the missing evidence that could change the interpretation. |
| Change | Proposed files or small edits, result and closest counterexample. State the assumption behind the decision. Separate source custody from any proposed transfer. |
| Test | Command, expected values or tolerance, check actually completed and one discriminating test still to do. Give a useful alternative if blocked. |

For example, a proposed mathematical counterexample can settle whether an ordering follows from marginal detection rates. Reproducing it against a reduced selection cannot establish which sites were visited. Keep the existing `Reviewed` line in the handover. Add the date and **specific scope** next to the new evidence. State which field question remains open.

### Compare two handovers offline

Suppose a study began with one reduced selection, and a second verified selection arrives before a complete checkout is available. Both can contain work that the other omits. Use two independently retained digests and a trusted version of the reader that recognizes both selections. With the original ZIP and expected digest in `file` and `expected`, supply the other ZIP and digest as `other` and `other_expected`.

~~~sh
python -IS scripts/research_packet.py --verify "$file" --sha256 "$expected" --compare-packet "$other" "$other_expected"
~~~

For older editions, use a separately trusted `scripts/research_packet.py` whose `--help` lists `--compare-packet` and which accepts both file lists. Obtain the tool at a known commit from an authorized source. Keep its SHA-256 with both packet hashes. Never use an unverified reader to establish its own identity.

This reads the two ZIPs in memory, verifies each source against its manifest and reports both revisions, declared scopes and the paths that differ in membership, bytes or mode. No Git, extraction or execution of their programs is required. Exit 0 means identical selected source paths, bytes and modes. Exit 1 after a completed comparison means differences. Investigate verification failures separately. Record both input identities, even when the selected files agree.

The reader checks a declared agenda against its own topic links. A methods selection must add only recognized portable files to such an agenda. Earlier selections may include fewer methods. An expanded selection must match the entire path list. These checks cannot establish the scientific content or sharing rights of a file.

The labels `first only` and `second only` refer to the **selections**. A methods packet includes calculations absent from an agenda of the very same revision. Check whether a changed study, data edition or unexamined control affects your conclusion. A comparison does not establish which commit is later. It excludes unselected work, drafts and the three generated receipts from its difference count. Inspect the current instructions separately. Preserve the original selection for replay. Use the full checkout route below before integration.

### Reconcile with a checkout

From a complete checkout, inspect pending changes, current upstream and open reviews. Before integrating a draft, compare its original verified files with the intended local integration commit. Here `file` is the original ZIP and `expected` its independently retained SHA-256. Substitute the topic under review.

~~~sh
current=$(git rev-parse --verify 'HEAD^{commit}')
python -IS scripts/research_packet.py --verify "$file" --sha256 "$expected" --compare-to "$current"
python -IS scripts/research_brief.py --topic volume --changes --plans
~~~

The first Python command exits with status 1 **after listing differences** if any selected paths have changed. A failed verification or unavailable commit also requires investigation. Check that the printed comparison includes the expected two revisions. The earlier Git objects need not survive. The tool derives the original blob IDs and file modes from the trusted ZIP and reads only the destination tree entries at those paths. It does not open later study contents or inspect extra files. The second command checks the current handover against its earlier review, including direct local evidence that might never have entered the ZIP. Neither compares local drafts, verifies study completion or discovers all new work.

- Compare changes in inputs, controls, edition, intended outcome and decision criteria before reusing a calculation. Reconcile other evidence and changed instructions as well. With no packet, compare the original files by revision or independently retained hashes.
- Preserve intervening work even when a patch still applies. Reapply only the intended change. Rerun the affected checks on the integrated files. Mark work provisional if a required dependency cannot be reconciled.
- Advance the [topic review](README.md#maintain-the-agenda) only after accounting for evidence changes since the recorded review. Keep superseded evidence traceable. Follow the [outgoing review](WORKFLOW.md#inspect-the-commits-that-will-leave-the-workspace) before transferring anything.

## Preserve progress

Follow the [scientific workflow](WORKFLOW.md). Record the question, inputs and source locators, assumptions, check, strongest counterexample, remaining uncertainty and next decision. Anchor any change to the inspected revision and the evidence you actually examined. Preserve it in the relevant study and [topic handover](README.md#maintain-the-agenda) or a patch against the known base if the session can only stage work. Reconcile with current upstream before integration. Never stage a partial export as a replacement repository. An absence in the export gives no reason to delete an upstream file.

Use a full checkout to run the normal strict brief, navigation, affected tests and [release checks](../maintenance/README.md) before publication. If that is unavailable, report which checks remain and where the work is recoverable. The [export test](../../tests/test_research_brief.py) exercises the listed files in isolation. The [packet tests](../../tests/test_research_packet.py) additionally challenge source selection, completeness, offline identity and accidental changes. Keep the explicit file list and tests aligned when adding handovers or changing these examples.
