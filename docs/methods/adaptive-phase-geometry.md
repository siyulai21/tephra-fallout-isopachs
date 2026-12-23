# Sharing dispersal geometry across fallout phases

**Development experiment, input revision `9ef74f38`.** All controls and candidates use [Angular Reach + gap thinning](gap-thinning.md). The new approach fits one background to the sections, then fits a positive partition using all the selected observations. The [existing joint model](joint-phases.md) starts with a separate background for each directly observed phase. The published reconstructions and CLI remain unchanged.

## Reading a section

`ThicknessCompleteness` qualifies the material actually measured. `SequenceScope` and the field audit tell us how much of the eruption that material represents. Uncertain correlation does not by itself remove the thickness information.

| Evidence accepted for this eruption | Contribution to the joint fit |
|---|---|
| Whole bed, including an accepted standalone undifferentiated bed | One observation on the sum with its measurement, minimum, upper limit or both range endpoints. A reviewed uncertain ALL can be included explicitly. |
| A named component, subset or explicit alternatives | One likelihood on the specified sum or an equally weighted mixture over candidate sums. |
| An unidentified primary component with thickness t or minimum t | The whole section is at least t. This gives no phase-specific datum. |
| An unidentified primary component in [a, b] | The whole section is at least a. Missing units can make it thicker than b. |
| Only an upper limit on an unidentified component | No whole-section ceiling follows. Retain the source limit for use if the component is identified. |

Use a section only once. To aggregate lower endpoints first establish disjoint primary beds at the same physical section. Mixed, reworked or potentially duplicate deposits need individual review. The additional floors enter the joint adjustment, leaving its initial background and direct phase support fixed. They never qualify as exhaustive sections for the curve. A user can pass a known partial undifferentiated package this way before the usual standalone-total rule applies.

```python
from empirical_isopach.core.phases import read_phases
from empirical_isopach.models import phase_volume, shared

source = read_phases("data/inputs/vesuvius-pollena-472-phases.csv")
source = source.select([r.evidence != "DV472-146-E" for r in source.readings])
study, floors = shared.prepare(source, ("472_PRIM", "472_ASH"),
                               partial_sections=["AEC-T5b"])
layers, plan = phase_volume.reconstruct(study, floors)
summed, rechecked = plan.recheck_total(study)
print(study.unresolved, floors.evidence, plan.all_matched)
for unit, match in zip(study.names, plan.matches):
    print(unit, match.status, match.scale)
```

`whole_sections` requires one cumulative ALL per audited section. `partial_sections` requires unresolved, non-overlapping positive beds. At Aeclanum, 8–11 cm plus 18 cm gives ≥26 cm. Keep the baths at their shared location out of this test. For a derived-floor sensitivity only, pass `one_sided=True`. This uses a lognormal survival probability for the extra floors. The default fits [minima at threshold](reported-minimum-fitting.md). Keep sections, aliases and locations together across splits.

## From a background to volumes

1. [Build the geometry](../../src/empirical_isopach/models/shared.py) from one section sum or defensible minimum per section. Keep interval and ceiling qualifiers where the whole section permits them. Fit a regularized log correction to the background and partition thickness by softmax. A total informs thickness directly. It constrains shares only through the joint fit to component data. Each reading contributes one event to the adjustment. Reuse of the survey for the background makes this a conditional two-stage estimator.
2. Each logit has an intercept and radial term. In the common control these are the only terms. The other fits also allow two directional tilts to change between near and far. Multiply directional freedom by n/(8+n). Fixed sharing counts unique direct locations for that phase. Adaptive sharing uses their Gaussian-weighted count around log(1+r/L), width 0.7, where L is the median nonzero training distance in the equal-area chart. As support fades, the phase inherits more of the background direction. A single package reproduces the background without an adjustment.
3. [Select ranks](wrapped-volume.md) on the sum using only exhaustive sections, including qualified bounds and assumed totals. Use direct sites for each phase. Require three agreeing locations on each side, ≤5% area refinement change, no rim contact and ≥5 consecutive quarter-octaves with decreasing area. Take the longest run with ≥50% perimeter in the hull, breaking ties toward the thicker outer rank. Label the bracket-only fallback separately. Choose the number of continuous exponential segments by outward prediction from 55%, 70% and 85% prefixes.
4. [Anchor the law](../../src/empirical_isopach/models/phase_volume.py) at the thinnest retained rank. For x = √area in km and T in cm, integrate 2 × 10⁻⁵ x T(x) dx in km³ from zero to √Earth area. This deliberate two-ended extrapolation differs from the conventional mapped core plus exponential tail. No integral of unsupported contours supplies the target.
5. Average the phase proportions across all crossings of each selected total contour, weighting by r / |d log T / dr| and angular quadrature. Assign the exponential volume in each nearest-rank x bin to that composition, holding the edge proportions for both extrapolations. The allocations sum to the guide. A phase without its own curve has only a conditional allocation.
6. Solve for a radial dilation of 0.5–2, preserving the Earth rim. Reselect the phase ranks and refit after every trial. Stop after four attempts. Require relative mismatch ≤10⁻⁵ and no loss of a majority screen. A failed match retains its input map for forecasting, with the failure reason. Always recheck the physical sum. Even successful phase fits can change the total curve.

## Geographic prediction and geological review

Four unbuffered geographic folds per register keep identical locations together. Repeat section aggregation, background estimation, calibration, rank selection and volume matching on training rows alone. Use 193 × 240 nodes for multiphase figures and 97 × 120 in folds. Compare 1,699 operators in eight multiphase scenarios. Of these, 1,350 are point targets, 341 are qualified bounds and eight have competing interpretations. Keep those eight in the training likelihood and outside single-answer scores. Report mean absolute natural log error and factor-two counts. These are development comparisons with shared surveys, including repeated evidence at some sections.

| Point targets | n | Common | Fixed | Adaptive | Guided with fallback |
|---|---:|---:|---:|---:|---:|
| All | 1,350 | 0.7970 | 0.7796 | 0.7778 | 0.7826 |
| Individual packages | 1,148 | 0.7636 | 0.7444 | 0.7422 | 0.7488 |
| Total | 187 | 1.0018 | 0.9958 | 0.9963 | 0.9906 |
| At or beyond the training 75th distance percentile | 258 | 0.8020 | 0.8585 | 0.8463 | 0.8501 |
| Direct phases adjusted in that fold | 267 | 1.0086 | 1.0410 | 1.0433 | 1.0717 |
| Adjusted and predicted inside the retained band | 136 | 0.7009 | 0.7216 | 0.7214 | 0.7269 |

Adaptive and guided each put 830 points within a factor of two. Their medians satisfy 189 and 192 bounds respectively. The last two subsets are conditional diagnostics. A wider exploratory search over height and radius reduced the factor-two count to 822 and increased overall error to 0.7928.

| Scenario | Operators | Phase bands / matched / phases | Total exponential → refit, km³ | Three-scale review and decision |
|---|---:|---:|---:|---|
| Novarupta AB, CD, E, FG, H | 112 | 1 / 0 / 5 | 17.35 → 17.35 | AB and CD extend well beyond direct control. Inner peaks shift 5–7 km from the vent. H alone has a bracket band. Defer. |
| Tambora F1–4, late | 150 | 4 / 2 / 5 | 44.66 → 67.25 | Reject the combined adjustment. F4 nearly doubles its radius and the late maximum lies 78 km from the vent. Two late minima cannot establish the allocated 24.20 km³. |
| Mazama BAB, LPU, DAB, UPU, CIA | 490 | 4 / 3 / 5 | 111.64 → 109.62 | Reject the detached southeast BAB lobe and LPU thickness reversal even on retained ranks. CIA has one direct site. The field-unit window includes possible precursors. |
| B-Tm P1, P2 | 160 | 2 / 0 / 2 | 38.55 → 38.55 | Smooth eastward envelopes, weak phase separation. Both curves rely on brackets alone. |
| Pollena primary and ash | 178 | 2 / 2 / 2 | 0.6124 → 0.6246 | Nested proximal shapes and shorter ash reach. A 0.54× ash radius relies on brackets. All-point error rises from 0.753 to 0.775. Keep as a feasibility example. |
| Spurr June, August, September | 69 | 3 / 0 / 3 | No total band | Directional changes appear regionally. The shared eastern tail lacks June control. One whole site. |
| La Soufrière U1–3 and U4–7 | 159 | 3 / 0 / 4 | No total band | Smooth but similar offshore envelopes. Survey truncation at the coast cannot identify thin-bed reach. |
| Fuji A–Q | 381 | 6 / 0 / 17 | No total band | Strong eastern elongation, similar outer shapes. Inspect C’s split and E’s proximal waist. Five whole sites. |

Use the [Novarupta packages](joint-phases.md), retain 57 standalone totals and reserve K192 and PP67 as partials. Tambora F5 and F6 each give one minimum on the late group, SU-1B a total minimum. Omit potentially overlapping TB141/142. Use the audited sequence reductions for Corbetti WKYP, Al Madinah and Oldoinyo Lengai. The three single-field controls retain their published median grids. Ordinal beds are not correlated between sections.

**Attribution follow-up.** Test 36 extra floors across Mazama (25), Novarupta (7), Fuji, Pollena, St Vincent and Tambora (one each). Treat T7S1 as conditional on primary accumulation despite possible ponding. Keep each new section with its nearest original location in the fold split. Mean held-out minimum negative log probability at conditional log SD ln 2 is 0.876 without, 0.925 at threshold and 0.855 one-sided. Corresponding original point errors on these six cases are 0.7794, 0.7809 and 0.7787. Mazama’s guide moves from 111.64 to 100.81 or 114.14 km³. These are sensitivities to attribution and reporting assumptions. The small score difference does not establish a universal observation policy.

**Retain adaptive sharing for development. Decline routine volume enforcement.** Seven phase matches include only two majority-screen matches. Test a joint constraint on the recombined curve and phase-specific spatial support before moving any published contours.
