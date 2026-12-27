# Five ash correlations and the direction of sampling

[Follow-up plan](PLAN.md) · [Field interpretation](FIELD.md) · [Sample identities and analytical coverage](evidence/README.md) · [Signed fit study](../PROTOCOL.md) · [All 37 T1 readings](../T1.csv)

**Removing the five ash-only beds also removes the only four sampled bearings inside a 142.51° gap.** All four are Gardner sections at similar radii west of Main Crater. The fifth, 66, is an incomplete eastern section assigned a repaired location. Its deletion has little effect on these geometry diagnostics. No station in this group has an independent analysis here that establishes its eruption phase. The appropriate interpretation of `omit-ash` is a combined change in correlation, sampling and thickness information.

Keep Nicholson's reported assignments and the existing sensitivity. A large numerical response would warrant checking the extrapolation into this sector. It cannot determine whether the five beds belong to T1. In particular, absence of white pumice from a short log of millimetre-scale ash is weak evidence for a later phase.

![Range against clockwise bearing. Four western ash directions fill the gap between site 30 and AC-01. The repaired site 66 lies in a cluster of northeast bearings.](support.svg)

## Which positions carry the change?

At the principal vent, the four Gardner beds AC-02 to AC-05 lie 5.87–6.57 km away between 217.27° and 285.58°. Their reported thicknesses range from 1–2 mm to 2 cm. The two surviving sites on the edges of the gap have quite different geology. Site 30 has 3.5–4 cm of gray pumice and ash at 1.84 km. AC-01 has 86 cm of tan pumice at 2.97 km. Both are much nearer the vent. Neither supplies a depth along the unsampled bearings.

[Radial and angular coordinates](sites.csv) · [All 32 combinations and five controls](geometry.csv) · [All single omissions](single.csv) · [Widest achievable gaps](widest.csv)

| Retained survey | Distinct positions | Positions at 1.5–10 km | Occupied sectors there¹ | Largest gap | Directional support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Principal | 37 | 29 | 7 / 7 | 53.07° | 0.31457 |
| Drop 66 or place it at 63 | 36 | 29 | 7 / 7 | 53.07° | 0.31443 |
| Drop AC-02 through AC-05 | 33 | 25 | 5 / 5 | 142.51° | 0.04591 |
| Also drop 66 or place it at 63 | 32 | 25 | 5 / 5 | 142.51° | 0.04563 |
| Drop all Gardner stations, keep 66 | 32 | 24 | 4 / 5 | 169.71° | 0 |
| Keep complete beds only | 31 | 27 | 7 / 7 | 59.29° | 0.29911 |
| Drop all three position repairs | 34 | 27 | 7 / 7 | 53.07° | 0.31256 |

¹ Eight 45° sectors with north as an edge / with north at a sector centre. Intervals include the lower endpoint and exclude the upper one. Counts use distinct positions, including in the two literal-coordinate challenges where 66 coincides with 63. No depths were pooled, refitted or changed.

* Site 66 lies at 60.49° and 11.25 km using the [repaired position](../POSITION.md). Its directional taper weight is only 0.0146, compared with 0.49–0.58 at AC-02 through AC-05. It has no influence on the count inside 10 km. The signed fit uses 1 cm at the adopted position as a point, carrying the minimum flag. That value can still affect thickness inference. The duplicate comparison says nothing about that likelihood.
* Among the five, dropping only AC-05 increases the gap most, to 72.91°. Over the entire survey, dropping **30** has the largest single effect, to 93.20°. In cyclic bearing order the longest possible gap after dropping `k` sites spans `k + 1` consecutive steps. Even three removals can open at most 138.24°. At least four are needed to reach 142.51°. The particular four Gardner sites suffice.
* The [signed design](../plan.csv) has positive directional support in both the principal and `omit-ash` runs. Both use `local-direction`. Dropping all five Gardner positions, including thick AC-01, reaches the zero floor. That geometry-only example is distinct from `omit-ash`. Zero here means the ridge criterion for extra directional information is not met.
* Removing only the six minima instead reduces outer range from 15.53 to 11.05 km. The annular sector counts stay fixed. That change in outer constraint warrants a different geological check.

## How special are these omissions in this survey?

The [deletion census](deletions.csv) includes every five-record subset. A [separate count from the retained endpoints](ARCS.md) shows why **all 98** omissions meeting the angular threshold involve AC-05. Counts include ties and the observed omission, using the tolerances in the plan. “Both” means a gap at least as wide and support at most as high as with the five ash-only beds removed.

| Omitted records | Sets | Gap ≥ observed | Support ≤ observed | Both | Sets disjoint from ash group | Both among disjoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any five | 435,897 | 98 | 198 | 64 | 201,376 | 0 |
| Three measurements, one interval, one minimum | 85,008 | 6 | 6 | 4 | 39,900 | 0 |
| Also four Gardner, one Nicholson | 24 | 6 | 6 | 4 | 0 | — |
| Also one repaired position | 12 | 3 | 2 | 2 | 0 | — |

None of the disjoint sets even meets one criterion. Among all disjoint sets the gap reaches 131.84° and support falls to 0.06896, as separate extrema. The geometry overlap matters. Four of five Gardner records are in the disputed group, so no disjoint set can match the observer counts. Among the [24 class and observer matches](matched.csv), all four joint cases remove AC-02 to AC-05 and pair those with one of 46, 47, 62 or 66. Only 47 and 66 satisfy the repair count. The latter is the observed case.

The classes here are field evidence. The [fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/aniakchak-1931-t1-nicholson-2003-fitting.csv) models every reported minimum at the printed value and keeps its flag. All seven intervals retain their endpoints.

The locations were chosen in a single field programme. Subsets share most readings. These counts describe the geometry available in that programme. They provide no sampling probability or significance level. Observer, azimuth, radial concentration, and a cluster of thin beds remain confounded. The count of controls cannot separate them.

## Validation and next field evidence

The [nine fixed masks](masks.csv) retain ≥2 Gardner sections in every training set. Geographic fold 0 and quadrant 2 hold out AC-03 to AC-05 together. Geographic fold 1 and quadrant 3 hold out AC-01 and AC-02 together. Geographic fold 3, quadrant 0 and the distal test all hold 66. No ash site is excluded by the buffer. These are repeated predictions on shared evidence, and none tests loss of every Gardner position. Evaluate agreement with the reported minimum separately from interval agreement and errors on measured beds.

A discriminating observation would be a continuous section roughly 5–8 km to the west or southwest with the opening pumice and an independently identified T2 sequence, traced laterally toward these thin beds. Direct work on the paired A/B specimens at AC-03 and AC-04 could also help. The interpretation would have to survive mixed or inherited ash, overlapping juvenile compositions, and the common recurrence of silty beds. Dating a bed from direction alone would use the pattern we seek to reconstruct.

## Reproduction

The question was motivated by the [first-tier investigation](../PROTOCOL.md). This was registered **after** the initial volume and bearing contrast was known. The [plan](PLAN.md) describes that information. This independent diagnostic makes no fit estimates. Use the signed study's `principal` and `omit-ash` paired exports for bulk integrals, fixed-frame 1.5–10 km first moments and refinement flags. The bearing here is to a site. A model's mass-weighted bearing is a separate quantity with a strength criterion.

Run from the repository root in the scientific environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.aniakchak_1931_ash
python -m benchmarks.aniakchak_1931_ash_replay
python -S -m benchmarks.aniakchak_1931_ash_sources
python -S -m benchmarks.aniakchak_1931_ash_figure
python -m pytest -q tests/test_aniakchak_1931_ash.py
```

The [analysis](../../../../benchmarks/aniakchak_1931_ash.py) checks the frozen manifest and reads the [fitting rows](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/aniakchak-1931-t1-nicholson-2003-fitting.csv). It restores source order after model ingestion before binding any site labels. It writes new CSVs with `--output NEW_DIRECTORY` or otherwise compares released bytes. The [figure](../../../../benchmarks/aniakchak_1931_ash_figure.py) reads the released CSVs. The [source checks](evidence/README.md) can also be repeated from the public originals.

Use physical coordinates `p = (x/s, y·s)` in the WGS84 Lambert equal-area chart at the fixed Main Crater vent. Let `r` be their norm in km, `z = p / √(9+r²)`, `w = max(0, 1−r²/144)²`. In each retained set centre `z` on its weighted mean. For its weighted sum of outer products `C` after centring, the [model support](../../../../src/empirical_isopach/models/wrapped_angular/geometry.py) is the positive part of `Σ λ/(λ+2) − 1` over the two eigenvalues of `C`. Equivalently take the positive part of `(det C − 4)/(det C + 2 tr C + 4)`. Subtracting omitted weighted moments before centring avoids per-subset decompositions.

The [second calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/aniakchak_1931_ash_replay.py) instead enumerates every retained 32 from the reported-only CSV, sorts angles counterclockwise from east, centres the retained positions directly and diagonalizes each matrix. It agrees on every count and on the matching sets. The scenario generator also checks support against the original singular-value implementation. The [plan](PLAN.md) fixes the comparison tolerances to 10⁻⁸ degree and 10⁻¹⁰ support units.
