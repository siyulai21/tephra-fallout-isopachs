# Which Mazama layers belong in the fallout total?

17 December 2026 UTC · [Field evidence](CONTACTS.md) · [Separate readings](READINGS.md) · [Case and published maps](../../../eruptions/mazama/README.md) · [Research question](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/research/work/phase-evidence.md)

**The choice of eruption changes the shape of the inferred deposit.** Lower pumice adds at least a quarter of the recorded upper thickness at 20 of 22 east-southeast sections and 22 of 55 north-northeast sections with two plain readings. At some distant sites the two layers cannot even be distinguished. The archive does not establish that both lower lobes fell during the caldera-forming event.

Keep the **climactic airborne deposit**, including its co-ignimbrite ash, separate from a **longer sequence** that also includes earlier fallout. A full local thickness is the sum of disjoint airborne contributions within the chosen time window and at a common bulk state. A lower pumice can be real and well measured yet belong to another eruption. A late fine ash can be missing from a pumice measurement yet belong in the target. [Mount Bachelor](CONTACTS.md#mount-bachelor) illustrates both issues.

![Adding the lower bed produces larger relative additions to the east-southeast. Among 207 sites whose inputs stayed fixed, 29 fitted medians rose by at least 10% and six fell by at least 10%.](window.svg)

These are development comparisons with the current 304 locations. The principal data, contours and volume are unchanged. A stronger candidate lower bound of **51.6 cm at Mount Bachelor** depends on contacts discussed below. There is no secure new whole-deposit measurement.

## What is measured at the same place?

[Young’s Appendix](../../../data/audits/Mazama/young1990-appendix1.csv) has separate positive lower (L) and upper (U) pumice readings at 100 of [138 sections](sections.csv). Of 106 Appendix IDs used directly in the [release](../../../data/inputs/mazama-young-sections-reported.csv), 97 have both. Three additional pairs have [possible duplicates](links.csv) in later fieldwork. Neither they nor six joined readings enter the comparison. The [inventory](../sources/young.csv) and [numbered register](../../../data/audits/Mazama/young-marker-review/section-register.csv) retain the other decisions.

| Direct sections | Count | Added cm, median (range) | Median increase over U | ≥10% | ≥25% | ≥50% |
|---|---:|---:|---:|---:|---:|---:|
| Add L, plain readings | 78 | 23.5 (0.3–1,100) | 31.75% | 51 | 42 | 27 |
| Add L, including minima | 97 | — | — | 51–66 | 42–52 | 27–35 |
| Add L and both ashes, plain readings | 17 | 18 (1.5–86) | 11.40% | 9 | 4 | 1 |
| Add L and both ashes, including minima | 22 | — | — | 9–13 | 4–7 | 1–3 |

[Threshold calculations](sensitivity.csv) use the **sitewise** addition divided by U. Ranges of counts reflect logical bounds from the printed minima alone. At 107, L ≥245 and U ≥500 imply at least 745 cm combined, while 49% is neither a lower nor an upper bound on L/U. At 086 the same joined minimum of 1,200 cm appears twice. Young’s key on p. 299 identifies J, +, T (thin or reworked), MP and ML (clast sizes). Printed zero, T, less-than and blank all preclude the positive-bed calculation for that combination. A plain component can still give only a minimum for the whole event. Page numbers in [sections.csv](sections.csv) are PDF ordinals for tables 1b and 1c.

**Selection matters.** On the [same 17 walls](same-walls.csv), L alone adds a median 9.65% and the two ashes alone add a median 1.13%. Every subtotal increases when both ashes are included. The lower 11.40% compared with the first row reflects which walls have four readings. At 001 the two pumices sum to 162 cm. Adding 0.75 cm of basal and 1 cm of divider ash gives 163.75 cm. Even that sum omits any later fallout.

## Can distance explain the contrast?

[The exploratory screen](DIRECTIONS.md) compares geographic sectors, without assigning eruption identities. At the reference location and after shifting the registration to Upper Kirk, the [groups](groups.csv) agree for all [97 pairs](directions.csv). Median L/U among plain pairs is 108.19% ESE versus 10.76% NNE. The one other bearing gives 23.87%. Excluding five plain pairs within the registration allowance of a sector edge leaves 20/20 versus 19/52 reaching 25%. Including minima gives 20–22 of 24 versus 19–24 of 61 in those interiors. The allowance tests known map alternatives only.

* Among [nearest radii](matches.csv) within 10%, ESE has the larger L/U for 19/20 ESE queries (18 different partners) and 36/36 NNE queries (16 partners, 16 queries too distant). Together these give 41 distinct pairs. At 065 versus 024 the increases are 60% and 68.83% respectively. Considering **all** 184 eligible comparisons reveals a second reversal at 067 versus 004.
* In 15 **mutual** nearest pairs, no section repeats. ESE always has greater L/U but always thinner U. L itself is thicker in only 12. Median paired differences are +14 cm L and −121 cm U. Only two of the 184 comparisons match U as well as radius within 10%, both using 087. A small denominator can amplify the apparent contrast. [Checks without reuse](READINGS.md#challenge-to-the-geographic-result) test this directly.

Locations cluster, visits share survey decisions and neither sector covers a random sample of exposures. These counts cannot be weighted as independent tests, converted to missing volume or used to date L by bearing.

## How far does changing the inputs reach?

We refitted the same wrapped angular model six times. The [design](INFLUENCE.md) fixes one input change at a time, preserves all other rows and queries median primary thickness at the original positions. Lower bounds enter the fit at the reported minimum under the [release convention](../../../docs/methods/reported-minimum-fitting.md). The field smooths across sites and need not satisfy each minimum. No test data or predictive scores enter this comparison.

| Change from baseline | Median change at 20 ESE sites | At 52 NNE sites | Unchanged sites moving ≥10% either way | Largest absolute shift among unchanged sites |
|---|---:|---:|---:|---:|
| Count the fine ash at Mount Bachelor, 44 → 51.6 cm | +0.01% | +0.33% | 0/303 | 0.41% |
| Omit Mount Bachelor | −0.01% | −1.76% | 0/303 | 2.45% |
| Weaken the candidate to 25.8 cm | +0.06% | −0.88% | 0/303 | 1.15% |
| Add L at 78 plain pairs | +40.50% | +16.89% | 67/226 | 34.18% |
| Add L at all 97 separate pairs | +43.21% | +18.83% | 35/207 | 40.01% |

[Station medians in cm](medians.csv) · [Changes in percent](influence.csv) · [Input hashes and numerical checks](refits.csv). The two sector columns use the plain interior sites throughout, including sites whose inputs change. Join by site ID. Row order differs from the reported observations.

**A common comparison changes the interpretation.** Seventeen sites crossing 10% in the 78-pair test move into the changed group in the 97-pair test. On the same 207 unaffected inputs the counts are 50 and 35 against baseline. Comparing the two alternatives directly at these sites, shifts range from −5.08% to +9.68%. On the 198 sites outside all 106 direct Appendix records (the table file's `outside` group for both), the counts are 47 and 29 against baseline. Raising the screen to 20% in a follow-up reverses the ordering to 7 and 16. Fewer sites beyond one cutoff can coexist with larger effects elsewhere.

At **Mount Bachelor**, adding the cap raises the input by 17.3%, yet the fitted median moves from 23.86 to 23.94 cm, still far below even the upper pumice alone. A small influence does not resolve that local mismatch. Under the 97-pair change, **Upper Kirk Road** rises from 61.87 to 86.62 cm and **Medicine Lake** falls from 2.68 to 2.00 cm. The former reports a minimum of 35 cm and the latter an upper bound of 13.75 cm. Neither supplies an exact thickness to choose between fits.

The two large perturbations deliberately change the meaning of some observations while keeping others fixed. They expose the risk of mixing event definitions. Neither field estimates a consistently broader event. In a joint model a verified subtotal should constrain the corresponding sum once. An undivided distal bed needs alternative phase assignments, including uncertainty about the time window and preservation. A smooth fit to a sum cannot resolve that ambiguity on its own.

## Replay

From the repository root with [tested dependencies](../../../requirements-tested.txt), run the following. The section and laboratory checks compare exact output bytes. The tests independently reconcile the archived site changes and all six scenario inputs without fitting. The figure check regenerates the SVG in memory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.mazama_window --verify
python -m benchmarks.mazama_labels --verify
python -m benchmarks.mazama_window_figure
python -m pytest -q tests/test_mazama_window.py tests/test_mazama_followup.py tests/test_phase_sources.py
~~~

To repeat the fits in a fresh temporary directory on the same engine, use the extra commands below. Use `--output DIR` instead of `--verify` for a separate numerical comparison across machines. The signed posterior and the new baseline agree within 0.000001% at the sites in this run. On a different backend inspect rounding and thresholds before any scientific comparison.

~~~sh
scratch=$(mktemp -d)
for case in base cap omit half plain pairs
do
    python -m benchmarks.mazama_influence --fit "$case" --scratch "$scratch" || break
done
python -m benchmarks.mazama_influence --verify --scratch "$scratch"
~~~

[Original plan](PLAN.md) · [Input identities](inputs.sha256) · [Chemistry check](LAB.md) · [Source access and open questions](CONTACTS.md#sources-and-remaining-gaps). Replaying the diagnostics requires no private copy. Confirming the original observations does require access to the cited originals.
