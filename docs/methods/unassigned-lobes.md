# Can complete sections resolve more than one unassigned lobe?

**Development decision.** Keep the [published joint fit](joint-sps.md) with zero or one unassigned field. Spatially distinct sources of missing fallout are plausible. Neither candidate reliably recovers how many lobes are present. A lobe can combine several processes or represent only part of a single phase.

## Training rule

Use the [implementation](../../src/empirical_isopach/joint_sps/lobes.py) after [section conditioning](section-evidence.md). Freeze all named components, including any branches of an observed package. A missing unassigned field stays absent. Test two alternatives.

1. **Direction split.** Use the original positive differences at complete, attribution-open logs with a finite measurement or range. Exclude the vent. Give each position one bearing vote in the physical equal-area plane. Bisect along the first principal direction of the unit vectors and iterate nearest spherical means. For three groups, bisect the splittable group with greatest total circular dispersion. Order by clockwise mean bearing. Require pairwise separation of at least 60° with two positions from each group in the other's distance span. Each group needs independent SPS support including eight positions. Fit separate steered fields with their own segmented joins.
2. **Overlapping addition.** After examining the first results, keep the current excess geometry and initialize a second field on positive bounded remainders above the **whole fitted joint sum**. Apply ordinary SPS support without angular separation. This additional test allows overlapping directions.

For each proposal fit only the excess log multipliers against the original section events. Use the joint location weights, reserved package ceilings and one soft volume range on the sum. Named-bed costs cancel. Each log change has a zero-centred penalty of scale ln 2 and a search radius of three such scales. Initial differences carry no observation weight. Add component thicknesses at the query point and sum their segmented volumes. Never extrapolate the sum again.

For k lobes require a penalized loss reduction over the current fit greater than 2(k−1) ln N for N distinct complete positions. This is a heuristic complexity charge. Keep the highest gain above that charge among qualifying splits. Evaluate the overlapping addition separately. Veto a larger weighted squared ceiling overrun or greater log excursion beyond the volume band. Each lobe must exceed all other excess lobes at four of its own distinct seed positions. Require a displayable contour and one vent-containing loop per displayed rank and available 0.1, 0.25 and 0.5 cm probes. Screen for inward turns ≥20° or outward turns ≥90° at 2% perimeter chords. Inspect 1%, 2% and 5% chords and all three map scales separately.

## Paired tests

The [study edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037) had 47 published component fits, including 13 single-package controls. All component volumes reproduced to relative tolerance 0.000001. Of 24 with excess, 11 supported two trial sectors, two supported three, and 23 supported the overlapping addition. **No proposal passed** on the full data or in the 235 training splits. Selection therefore reproduced the current errors exactly.

The table forces each estimable proposal despite its veto. Compare mean absolute natural-log errors on the **same measured sections within each row**. Different rows have different masks. Withhold four geographic blocks in turn, then separately withhold the outer quarter by distinct radius. Keep visits together, rebuild both models from training data only and report missing predictions. These two designs overlap.

| Prediction | Spatial n | Current → trial | Distal n | Current → trial |
|---|---:|---:|---:|---:|
| Current with selection | 2101 / 2257 | 0.9243 → 0.9243 | 731 / 731 | 1.7414 → 1.7414 |
| Two sectors | 708 | 0.7932 → 1.0516 | 213 | 1.0694 → 1.1360 |
| Three sectors | 287 | 0.6256 → 1.0663 | 72 | 1.2024 → 1.4659 |
| Overlapping addition | 1695 | 0.8373 → 0.8388 | 486 | 1.0133 → 1.0001 |

Only one distal fold supported three sectors. For the overlapping addition spatial predictions above five times measured thickness rose from 70 to 78. Spatial errors on minima, ranges and ceilings rose by 0.0007, 0.0154 and 0.0056 respectively. With two sectors Mazama improved on 43 spatially withheld measurements (0.992 to 0.882) but the full-data gain was 5.31 against a charge of 10.94 and volume rose from 132.9 to 172.7 km³. No measured distal comparison supported that split.

All 511 inspected ranks across 74 proposed lobes enclosed the vent in a single loop. At 2% there were no 20° inward flags. Calbuco's overlapping trial had two sharp tips at 0.5 and 0.25 cm. Pinatubo's added lobe lacked a standard display level. Summing smooth lobes can introduce indentations. Four-node Gauss–Legendre quadrature along each grid dimension recovered individual volumes within 0.0005%. No field log independently measures these inferred lobes. Omitting a term from a held-out prediction tests conditional contribution only. Branch identities may change across splits.

## Recovery test and reproduction

Use the [ring fixture](../../tests/test_unassigned_lobes.py) with 1, 2 or 3 known excess lobes and 12, 18, 24 or 36 bearings at eight radii. At 161 × 240 the sector rule selected 2, 3, 2 and 3 lobes for a **single** true lobe. The volume veto kept one for all four two-lobe deposits. All four three-lobe cases selected three. The additive proposal failed on all twelve. Smoothness and improved training likelihood cannot separate angular sampling from true phase geometry. Test independent phase evidence and stable recovery under varied sampling before reopening promotion.

For each slug with a checked-in component JSON, use its registered phase table and the first interpretation from `scenarios(slug)`. Pass a fresh training table to this routine for the full run and each mask from `joint_sps.surveys.folds`.

```python
from src.empirical_isopach.joint_sps import evidence, lobes, surveys, validation

def compare(train, slug, held=None):
    resolution = (289, 480) if held is None else (161, 240)
    options = next(iter(surveys.scenarios(slug).values()))
    sections, _, _, current, _ = evidence.reconstruct(train, resolution=resolution, **options)
    selected, splits = lobes.compare(train, sections, current)
    addition = lobes.overlap(train, sections, current)
    for trial in (*splits, addition):
        if held is not None and trial.model is not None:
            rows = list(validation.records(held, None, current, trial.model))
            yield trial, rows
        else:
            yield trial, []
```

Use `free_error` for current and `joint_error` for proposed, restricted to matched rows by kind and scope. Include current predictions on abstention when testing selection. The experiment never runs in the catalogue builder.
