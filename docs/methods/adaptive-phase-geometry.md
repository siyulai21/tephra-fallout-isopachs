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
from empirical_isopach.models import shared, joint_review

source = read_phases("data/inputs/vesuvius-pollena-472-phases.csv")
source = source.select([r.evidence != "DV472-146-E" for r in source.readings])
study, floors = shared.prepare(source, ("472_PRIM", "472_ASH"),
                               partial_sections=["AEC-T5b"])
layers = shared.reconstruct(study, floors)
summed = joint_review.sum_grid(layers)
print(study.unresolved, floors.evidence, summed.log10_cm.shape)
```

`whole_sections` requires one cumulative ALL per audited section. `partial_sections` requires unresolved, non-overlapping positive beds. At Aeclanum, 8–11 cm plus 18 cm gives ≥26 cm. Keep the baths at their shared location out of this test. For a derived-floor sensitivity only, pass `one_sided=True`. This uses a lognormal survival probability for the extra floors. The default fits [minima at threshold](reported-minimum-fitting.md). Keep sections, aliases and locations together across splits.

## How much geometry to share

1. [Build the geometry](../../src/empirical_isopach/models/shared.py) from one section sum or defensible minimum per section. Keep interval and ceiling qualifiers where the whole section permits them. Fit a regularized log correction to the background and partition thickness by softmax. A total informs thickness directly. It constrains shares only through the joint fit to component data. Each reading contributes one event to the adjustment. Reuse of the survey for the background makes this a conditional two-stage estimator.
2. Each logit has an intercept and radial term. In the common control these are the only terms. The other fits also allow two directional tilts to change between near and far. Multiply directional freedom by n/(8+n). Fixed sharing counts unique direct locations for that phase. Adaptive sharing uses their Gaussian-weighted count around log(1+r/L), width 0.7, where L is the median nonzero training distance in the equal-area chart. As support fades, the phase inherits more of the background direction. A single package reproduces the background without an adjustment.

Keep the fitted maps for method comparison only. No published phase volumes follow from this exercise.

## Geographic prediction and geological review

Four unbuffered geographic folds per register keep identical locations together. Repeat section aggregation, background estimation and calibration on training rows alone. Use 193 × 240 nodes for multiphase figures and 97 × 120 in folds. Compare 1,699 operators in eight multiphase scenarios. Of these, 1,350 are point targets, 341 are qualified bounds and eight have competing interpretations. Keep those eight in the training likelihood and outside single-answer scores. Report mean absolute natural log error and factor-two counts. These are development comparisons with shared surveys, including repeated evidence at some sections.

| Point targets | n | Common | Fixed | Adaptive |
|---|---:|---:|---:|---:|
| All | 1,350 | 0.7970 | 0.7796 | 0.7778 |
| Individual packages | 1,148 | 0.7636 | 0.7444 | 0.7422 |
| Total | 187 | 1.0018 | 0.9958 | 0.9963 |
| At or beyond the training 75th distance percentile | 258 | 0.8020 | 0.8585 | 0.8463 |

Fixed and adaptive sharing place 828 and 830 points within a factor of two. Their medians satisfy 188 and 189 bounds respectively. On 125 withheld minima the conditional mean negative log survival probabilities at log SD ln 2 are 1.103 and 1.097. On 127 ceilings the losses are 0.580 and 0.587, and on 89 intervals 3.922 and 3.943. The small pooled improvement masks poorer results at Pollena, Spurr and Tambora.

### Inspect direct phase maps before any volume adjustment

At 0.1, 0.25 and doubling levels from 0.5 cm, fixed and adaptive sharing resolve 403 and 402 levels across 43 phase maps. Both produce eight extreme extensions, two measured reversals, two ≥90° outward bends and four withhold flags. Neither has repeated oscillation flags. At 2% of perimeter the adaptive maps have 30 vs 27 ≥20° inward bends, five vs two ≥45° inward bends and two vs one multi-loop levels. Inspect all three scales. A lower point error does not offset the extra splits and sharp turns.

| Scenario | Operators | Fixed → adaptive log MAE | Vent, regional and full-extent review |
|---|---:|---:|---|
| Novarupta AB, CD, E, FG, H | 112 | 1.5585 → 1.5587 | Peaks lie 5–7 km off vent. AB shortens from 1,150 to 918 km at 0.1 cm, CD lengthens from 846 to 923 km. Withhold both for excessive reach. |
| Tambora F1–4, late | 150 | 0.5201 → 0.5215 | F1 is nearly circular. Adaptive F2 adds a sharp waist. Both late maps extend beyond direct control, with the adaptive peak 78 km off vent. Withhold late. |
| Mazama BAB, LPU, DAB, UPU, CIA | 490 | 0.9104 → 0.9104 | Both flexible fits detach a southeast basal-ash lobe. Adaptive shortens it but adds two sharp inward turns. Both show two lower-pumice reversals. Reject these shapes. The northeast divider ash and UPU share much of their structure. CIA has one site. This window includes possible precursors. |
| B-Tm P1, P2 | 160 | 0.7774 → 0.7774 | Smooth eastward envelopes and similar inner turns. Weak phase separation. |
| Pollena primary and ash | 178 | 0.7513 → 0.7534 | Both enclose the vent and extend east-northeast. Primary 0.1 cm reach contracts from 386 to 259 km. |
| Spurr June, August, September | 69 | 0.7226 → 0.7258 | Near-source turns differ. The inherited eastern June tail remains poorly supported in both. |
| La Soufrière U1–3 and U4–7 | 159 | 0.6535 → 0.6486 | Smooth inner contours but similar offshore fans. Coastal truncation cannot identify thin-bed reach. |
| Fuji A–Q | 381 | 0.6311 → 0.6251 | Eastern elongation in both. E retains a waist. C splits only in the adaptive field despite shortening its 0.1 cm reach from 204 to 147 km. |

Use the [Novarupta packages](joint-phases.md), retain 57 standalone totals and reserve K192 and PP67 as partials. Tambora F5 and F6 each give one minimum on the late group, SU-1B a total minimum. Omit potentially overlapping TB141/142. Use the audited sequence reductions for Corbetti WKYP, Al Madinah and Oldoinyo Lengai. The three single-field controls retain their published median grids. Ordinal beds are not correlated between sections.

**Attribution follow-up.** Test 36 extra floors across Mazama (25), Novarupta (7), Fuji, Pollena, St Vincent and Tambora (one each). Treat T7S1 as conditional on primary accumulation despite possible ponding. Keep each new section with its nearest original location in the fold split. Mean held-out minimum negative log probability at conditional log SD ln 2 is 0.876 without, 0.925 at threshold and 0.855 one-sided. Corresponding original point errors on these six cases are 0.7794, 0.7809 and 0.7787. Mazama’s guide moves from 111.64 to 100.81 or 114.14 km³. These are sensitivities to attribution and reporting assumptions. The small score difference does not establish a universal observation policy.

**Decision.** Keep sharing as a development option, with no default change. Reject forcing independent phase volumes onto these maps. That separate trial increased pooled error to 0.7826, and the two Mazama defects above were already present before scaling. Require better phase-specific spatial control and independent tests before publication.
