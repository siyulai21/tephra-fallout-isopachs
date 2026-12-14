# Does swapping two thin beds explain a reversal in predictive score?

This is a **post hoc** follow-up to the [four reporting assumptions](../PLAN.md). The exploratory comparisons in the [recovered archive](../RECOVERY.md) are known, including the two one-station conditions below. Timing of the design only protects the additional contrasts. The question is whether adding either thin bed to a common training set changes the forecast distribution at the same 51 measured sites. These are development data.

## Inputs and concerns

For Mount St Helens 1980, the geographic block numbered 3 and the distal test each hold out 52 beds. They share 51. The 154 training rows in each differ by one exchange. Two entries in the [field crosswalk](../../../../data/audits/mount-st-helens-1980/cutler-review.csv) are involved.

| ID | Fitting CSV row | IAVCEI line | Source mm | Fitted cm | In training for |
|---|---:|---:|---:|---:|---|
| MSH-JD1 | 96 | 103 | 0.03 | 0.003 | distal |
| MSH-JD21 | 115 | 122 | 0.01 | 0.001 | geographic 3 |

The [survey audit](../../../../data/audits/mount-st-helens-1980/README.md) preserves both positives and notes zeros in a later workbook. Neither later zero has an independently justified upper limit. Keep the source values when present. Omission is a leverage test. Do not estimate a threshold from forecast performance. No claim of random allocation, independent disturbance or transfer beyond this survey follows from this exercise.

## Counterfactuals

Use the Mount St Helens input and engine in the recovery instructions, the original four laws, correction power 12, accelerated backend, one BLAS thread, the fixed crosswind-polar mode and each training set's own geometry. Keep the observations in their original model order. Check the SHA-256 of the full input, engine and both experiment modules before fitting. Keep the fitting conventions for the six intervals and twenty minima unchanged within each law. Preserve every other observation.

For each law use the common 153 training reports plus (i) neither station, (ii) JD1, (iii) JD21 and (iv) both. Use all and only the 51 common measured test rows. Include no target information in the likelihood. Recover both existing one-station fits by their signed predictions restricted to the intersection, with independent fresh replays as controls. Report failed or partial controls explicitly. Require matching ordered identities, continuation, screen count and maximum absolute error below $10^{-7}$ for log input, bed median, primary median, score and CDF for every matched prediction. Verify the same diagnostic thresholds as the four-law study. No map integral is required. Failures preclude a claim about the affected pair. Never replace a failed arm with a new budget.

## Outcomes

The primary comparison is threshold minus point, paired on measured-bed log density at the same sites. Use all 51 sites with equal weights. Contrast the gain in each one-station case against neither, and both stations against neither. Report both conditional station effects by adding each station with or without the other already present. Calculate the interaction as both minus each single plus neither. Apply the same arithmetic to the two fraction alternatives versus point and to the reduction in absolute log median error (point minus alternative). Retain scores for each law, number of central 95% misses on each side, screening counts, relative effective sample sizes, scramble differences and EP residuals. Supply site-level signed contributions. Check the means independently against the saved predictions. Record all signs. Small differences close to the replay tolerance warrant no directional claim.

A sign reversal on adding one station with the other fixed indicates sensitivity to the composition of the training data. An effect that changes direction depending on the other station indicates interaction. Comparisons of different validation memberships alone cannot distinguish them. A large change in screen size merits further numerical study and cannot by itself explain a forecast shift. The field and the screen both adapt to training. Stability of algorithmic diagnostics cannot prove either source correctness or stability of the exact unscreened posterior.
