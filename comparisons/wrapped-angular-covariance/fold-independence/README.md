# Does a held-out report affect the training set?

[One-row design](PLAN.md) · [Collective changes](MINIMA.md) · [Software comparison](PORTABILITY.md) · [Reproduce the tests](REPLAY.md)

**The 31 published surveys kept the same training and test sets in all 12,693 single-report challenges.** Restoring all 637 reported minima to lower limits also preserved every split. A deliberately constructed two-report change at Tambora did change the training set used to predict those two reports.

The distinction matters when applying the method to a new survey. Site locations alone determine the proposed buffer. The fallback to a shorter distance also uses information about which reports supply a point value. If that information becomes known only after a measurement, it can affect who trains a prediction even when the report itself is left out. The effect on forecast scores was outside this study.

## What was compared

We fixed the catalogue at [a0f19f51](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a0f19f51a2a2f11308f7b6229abfae975a1027f0). These are 4,231 accepted reports, including 3,029 measurements, 637 reported minima fitted at face value, 315 intervals and 250 upper limits. Locations can coincide. The same report can appear under more than one validation design.

For each input line we separately halved its value, doubled it and switched between a fitted point and a bound as specified in the [design](PLAN.md). In an interval the first two changes scaled both endpoints. We reran the production partition code from fresh canonical order. In six of the 12,693 runs the array order changed. These involved two Campanian records under each of the three challenges. The chosen buffer length and fraction, availability and sets of original line numbers never changed. No model was fitted or scored.

| Design | Tests with sites | Tests with training | Report entries in tests | Entries with training |
| --- | ---: | ---: | ---: | ---: |
| Geographic | 124 | 124 | 4,231 | 4,231 |
| Quadrants | 108 | 107 | 4,231 | 4,108 |
| Distal | 31 | 31 | 1,069 | 1,069 |
| Total | 263 | 262 | 9,531 | 9,408 |

Each perturbation concerns one report. The 9,408 supported report-by-design entries describe opportunities for an effect in each round. They are dependent. All 123 Hudson reports lie in a single quadrant. Its one populated quadrant has no training set, so it cannot yield a forecast. Subtracting 108 populated quadrant tests from 124 possible ones leaves sixteen empty quadrant tests. See the [design counts](designs.csv) and [survey counts](surveys.csv).

## Why qualifying as a point can matter

The [nested rule](../../../src/empirical_isopach/core/validation.py) starts with the median nearest-neighbour distance among distinct positions. For four outer geographic blocks, it checks each outer training set and three inner training sets, sixteen in all. Each needs six fitted points, four distinct point positions and a two-dimensional spread. A failure anywhere can shorten a shared buffer to half, a quarter or zero, or make the whole design unavailable. A report excluded from one block can be counted in a different block. Thus eligibility for training elsewhere can change the buffer here.

All 31 surveys passed at the proposed spacing. Independently reconstructing those sixteen training sets from the positions and checking every one-point removal found no failure of count, distinct positions or rank. Adding a point to an already sufficient set cannot remove one of its non-collinear triangles. These checks explain the observed insensitivity to the single changes. They also help distinguish the response magnitudes from the selection of record types.

The fewest points in any one baseline set was seven at Tambora. Count alone permits one removal there. The column `removable_before_count_failure` subtracts six from the minimum count at each survey. Distinct sites and rank can fail earlier than that count in other datasets. In the [joint minimum test](collective.csv), all 24 surveys with minima kept the full spacing after restoring every flagged lower bound. The smallest remaining count among these surveys was nine, at Mazama and Pollena. The seven surveys without minima served as unchanged controls. This test concerns classification for partitioning, independent of whether fitting minima as points is scientifically appropriate.

The [outer-only fallback](../../../src/empirical_isopach/models/wrapped_angular/validation.py) excludes reported minima when counting measured support, may count finite intervals towards distinct two-sided support and discounts ambiguous linked groups. None of these 31 surveys invokes that fallback. Synthetic tests exercise both definitions. Linked-site exclusions in the final public masks are distinct from feasibility in the earlier unlinked nested check.

## A counterexample with two points

In the [Tambora table](../../../data/inputs/tambora-supplied-observations.csv), line 5 is a 60 cm reading and line 6 a 20 cm reading. Both belong to [geographic block 2](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tambora/results/wrapped-angular-covariance/partitions.json). For a stress test only, represent both as upper limits. The effect does not depend on what values those limits take.

| Quantity | As released | Both reports changed |
| --- | ---: | ---: |
| Fitted points in outer 3, inner 2 training set | 7 | 5 |
| Selected buffer, km | 80.586137 | 40.293069 |
| Test reports in geographic block 2 | 6 | 6 |
| Training reports for that block | 17 | 18 |

The original six test lines are 2, 3, 5, 6, 8 and 9. Their identities stay fixed. Line 4 at 118.72° E, 8.45° S, reporting 10 cm, enters training. The effective information available for both targets changes. Neither target enters its own training set. This is an artificial change in the evidence class. Both source values remain as published. A [14-site construction](../../../tests/test_holdout_response.py) also demonstrates this mechanism for **one** held-out report.

Across all 31 surveys the design chose the first weakest set in loop order, then changed enough points in input order to leave five. The 1,361 artificial changes in these separate stress cases deliberately defeated full spacing. In 26 surveys the rule selected half, at Askja and Youngest Toba Tuff it selected a quarter. Across those 28 surveys, 116 blocks gained training reports, including 77 in which at least one changed report was itself held out. There were 1,564 affected report-by-block entries of that kind. Three surveys failed at every spacing, losing 24 previously available blocks in total. These were Laacher See, Mocho-Choshuenco (Pirehueico) and Mount St Helens. A lost block is separate from a supported block with different training. No smaller set of changes was sought. This construction measures neither a failure rate nor the prevalence of miscoding.

[Every count and changed line](evidence.json) is available. Keys like `3.2` identify zero-based outer and inner blocks. Report numbers count the CSV header as line 1. `targets` lists changed reports. `held_affected` counts the changed reports still in that test with different training. Other members of the same test can also receive a different prediction.

## Reproduction on a second installation

The first attempt to read the same sealed results in another environment failed. The Mazama buffer stored in the first environment was 6.2625756056616 km and the second installation calculated 6.262575605661683 km. The data and released memberships matched. A small change can still matter at a distance threshold. We retained the strict byte comparison, [specified a second census](PORTABILITY.md) and restarted in an empty directory. The [replay instructions](REPLAY.md) distinguish a verified historical record from a numerical recomputation.

The [second installation](python311/evidence.json) completed all 12,693 interventions. [All 31 buffer lengths](portability.csv) differed, 11 larger and 20 smaller on repetition. The largest absolute change was at El Chichón, from 2.7668236891403115 to 2.766823689135014 km, about **5.3 nanometres**. These are differences between two floating-point calculations. Field positions do not have that precision. All individual responses, line identities, reorderings, group supports, failures, fallback choices and three published tables agreed exactly. Several software versions changed together. This comparison cannot assign a cause or guarantee the result for a station placed exactly on a threshold.

## Decision for future surveys

Preserve the released splits. When a measurement type can be learned only by observing the outcome, record that fact. Before opening new scores, compare the published rule with a fixed spacing determined from the sampling frame alone. Report support failures and compare the same targets under both rules. Do not choose the rule by forecast performance. For a comparison restricted to already published fits, make the training memberships and linked exposures part of the scientific record.

The perturbations cannot rule out selection during fieldwork, related exposures, different site coordinates, transformations not tested here or effects in new surveys. They also cannot establish calibration or choose a volume estimator. A known sensor threshold and a below-threshold **outcome** are different pieces of information.
