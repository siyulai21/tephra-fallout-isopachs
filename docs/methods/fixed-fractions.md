# Spatial phase fractions on a fixed fallout field

A way to ask **how much of this particular deposit could belong to each phase?** Keep every isopach and the bulk volume of an [Angular Reach + gap thinning](gap-thinning.md) sequence field. Estimate composition only. This is a conditional development tool. The published model, case inputs, maps and validation remain unchanged. Use the [joint reconstruction](joint-phases.md) if component evidence should also change the total.

## Run the joint model with a whole-deposit fit

The joint model now has two routes. With a verified sequence field it keeps the original joint fit wherever each phase has enough direct support. If one or more phases lack that support, it estimates anchored shares of the supplied field. Numerical failures still propagate. Without a sequence, unsupported designs still stop. To fix the total even on rich data use `--fixed-total`.

Run from an [installed checkout](../../README.md). At Santa María the S, R and A packages need shared support. At Pollena the two direct fields are feasible. Keep US2 instead of the overlapping US1 alternative at Pozzonuovo.

```sh
tephra-isopachs joint santa-maria-1902 --phases P S R A \
  --sequence-input santa-maria-1902 \
  --sequence-fit eruptions/santa-maria-1902/results/angular-reach+gap-thinning \
  --output results/santa-maria-shared

tephra-isopachs joint vesuvius-pollena-472 --phases 472_PRIM 472_ASH \
  --exclude DV472-146-E --fixed-total --sequence-input vesuvius-pollena-472 \
  --sequence-fit eruptions/vesuvius-pollena-472/results/angular-reach+gap-thinning \
  --output results/pollena-fixed
```

The CLI checks the receipt, method, input hashes and vent. `review.json` identifies the route, unsupported phases, coefficients, section conflicts and figure warnings. `fields.npz` retains the exact whole grid. A pooled `--ghost NAME` must be in `--phases` and have no direct readings. The separately calibrated `--latent-phase` uses a different assumption about the total and cannot be combined with the sequence options.

In Python pass `sequence=grid` or a training-only fitted model to `joint.fit`. Add `fixed_total=True` to preserve that field unconditionally. Evaluate `phase_logs(xy)` on the result. For conditional sensitivity use `fractions.reconstruct(study, grid, mode="anchored")`.

Verify that the grid covers the intended sequence, vent and survey edition. A single-layer grid would force every other layer to displace part of that one layer. The chart check cannot establish stratigraphic identity. See the [implementation](../../src/empirical_isopach/models/fractions.py) and [tests](../../tests/test_fixed_fractions.py).

## What is learned

Let $z=\ln T$ for fixed thickness in cm. Each logit has an intercept, a bounded profile $4b_i\tanh((z-c)/4)$ and optionally a broad directional term. Set $p=\mathrm{softmax}(\ell)$ and $T_i=T p_i$. Determine $c$ from the median log total over distinct informative training locations. A single unit gets the entire deposit. For prediction, interpolate **only the total** before applying the shares. Independently interpolated phase grids are contour diagnostics. Integrating the shares times the total on the same 4 by 4 within-cell rule preserves the original bulk volume over the whole Earth. These are partitions of a median field, with no joint posterior volume interval.

- **Profile** uses thickness alone. With $|b_i|\le0.4$, the derivative of $\ln T_i$ with respect to $z$ is at least 0.2. Every phase contour follows a level of the same total. Existing shoulders, extra loops and displaced highs can reappear at different levels.
- **Directional** uses east and north coordinates $x$ in the equal-area polar chart, radius $r$, rim $R$ and median positive informative radius $L$. Multiply $x/\sqrt{r^2+L^2}$ by $(1-r^2/R^2)r^2/(r^2+L^2/4)$. The tilt starts cubically at the vent and vanishes at the antipode. Bound each coefficient by ±0.75 and give it scale $0.8n/(n+8)$ for $n$ direct locations. It can still shift a peak.
- **Anchored** is the experimental default. It additionally multiplies the tilt by $d^2/(9+d^2)$ for $d=\max(0,\max z_{train}-z)$ over informative rows and caps $|b_i|$ at 0.25. The derivative of the multiplier has magnitude at most $\sqrt{3}/8$. Any two logits differ in slope by at most $0.5+1.5\sqrt{2}\sqrt{3}/8<1$. At fixed coordinates each phase thickness increases with the supplied total. At the maximum of the supplied field the tilt vanishes everywhere, so every phase shares that maximum. A displaced total peak remains displaced. Separate local peaks are still possible.
- **Constant** is a control with intercepts only.

For each audited event evaluate its candidate sums in linear thickness. Average event likelihoods over explicit alternatives, including alternatives that involve ALL. Give repeated occurrences of the same operator at one position a combined weight of one. Use the registered [threshold rule](reported-minimum-fitting.md) for minima, the original range or ceiling probability, a working log discrepancy of ln 2 and any known log error in quadrature. Penalize standardized coefficients by half their squared norm, with scales 2 for intercepts and 0.35 for profiles. Use bounded L-BFGS-B. A mixture optimum can be local.

A standalone undifferentiated bed enters as a whole bed, subject to the [evidence rules](joint-phases.md). Such beds and verified totals constrain the original field. Once fixed, their likelihood is constant in the shares. Exclude them from fraction fitting and feature scales. Never infer a phase from an uncorrelated bed. Compare disjoint lower endpoints within one section against the fixed median. A conflict can reflect preservation, measurement error or field error. Fractions alone cannot remove it.

For a [complete local section](section-completeness.md) combined from uniquely identified beds, use only its conditional composition score here. If a bed has a range, use the closest composition consistent with its endpoints. The supplied field has already fixed the total. No additional thickness residual enters the fraction fit. The phase predictions sum to that field everywhere, including where its median differs from a measured total. A verified whole bed without measured shares gives no fraction information.

## Missing phases and unlabelled lobes

Declare a geologically motivated extra, disjoint unit in the design **before** interpreting ALL. Pass its name as `ghost`. The prior centres its share at 0.10 when other intercepts are equal and features vanish. It is a regularization choice. The ghost may enter a subset but has no direct row or free directional tilt. Competition with other phases still changes its share. Multiple indistinguishable missing beds should stay pooled.

Compare omission, prior centres 0.01 and 0.40, and `tail_slope=-.9` versus `+.9`. Below the thinnest informative log total $z_0$, let $u=(z_0-z)_+$ and $s=u-(1-e^{-4u})/4$. Evaluate the share features at $z+s$ and add the chosen slope times $s$ to the ghost logit. Keep $T$ fixed. Pairwise logit derivatives are convex combinations of the original slopes and the scenario slopes. All informative predictions remain identical and every pure total is unchanged. This is an identifiability test, with no probability attached to the spread.

In a Tambora F1–F6 scenario with an additional unresolved fine fall, the anchored continuations give **0.152 and 5.665 km³** from the same 61.114 km³ field. Even a smooth result cannot distinguish those extrapolations. Hiding phase-specific information for Pollena ash, La Soufrière U3 and Aira AT4 gave only 3/75 factor-two hits with the 0.10 prior. The training total can still carry information about these beds. Do not report a recovered co-ignimbrite volume.

At Mazama [Buckland et al. (2024)](https://doi.org/10.30909/vol.07.02.853869) motivate ESE and NNE lower pumice components. Keep the [timing and site ties](../../comparisons/phase-fields/mazama/CONTACTS.md) open. A two-lobe mixture centred at 112.5° and 22.5° with concentration 3 worsened held-out lower-pumice log error from 1.449 to 1.680 and factor-two hits from 22 to 13 of 97. The remaining minimum failed both times. Reject that forced change. Dividing the already fitted LPU between the two hypotheses preserves predictions by construction. Changing the eastern weight from 0.25 to 0.75 moved its conditional allocation from 8.62 to 24.22 km³. Such a split needs independently correlated sections.

An exploratory comparison cancels the shared multiplicative thickness by scoring lower / upper pumice at 79 sections with both measurements withheld together. The predicted shares still use the fixed field. The paired prior improves mean absolute log ratio error from 0.857 to 0.769 at 22 eastern sites (67.5° to <157.5°). It worsens error from 1.315 to 1.538 at 56 northern sites (337.5° through north to <67.5°). One other site lies outside both sectors. Overall factor-two hits drop from 30 to 20. These sectors describe bearings only. Neither the ratio nor the thickness identifies a lobe at a site.

Match eastern and northern Young sections without replacement, maximizing the number within a radius ratio of 1.10 and then minimizing total absolute log radius mismatch. Of 22 pairs, 17 have thicker lower pumice in the east and all 22 have thinner upper pumice there. Lower / upper is higher in the east in 21 pairs. A014 versus A034 is the exception. The geometric mean east / north factors are 3.30 for lower and 0.327 for upper. The ratio contrast persists at 1.05 and 1.20 radius tolerances. These selected sections support a directional change between beds without resolving the two proposed lower units.

**Exploratory lobe separation.** Among 97 exact LPU sites, match three sectors (0–45°, 45–90°, 90–135°) without replacement as above, limiting maximum/minimum radius to 1.10. The middle is thinner than both flanks in 16/18 triples, at least 14 across all maximum-count matchings. The first two-axis fit reproduces one.
Let $d$ be bearing minus 67.5°, $m$ the training LPU median radius and $R$ the chart limit. Set $g=(1+\cos d)r^2(1-r^2/R^2)/(2r^2+m^2/2)$ and $w_\pm=\mathrm{sigmoid}(g(\pm6\sin d-3))$. Add $a\ln(w_++w_-)$ to the anchored LPU logit, fitting $0\le a\le3$ with penalty $a^2/2$. Allocate the pooled prediction in proportion to the weights. On the same folds LPU error falls from 1.528 to 1.027 (23 to 40 hits). Mean error across all 280 exact phase readings falls from 1.034 to 0.912. BAB, DAB and UPU errors worsen. In the full fit the two scenarios have zero sharp inward turns but their sum has six and predicts 18/18 troughs. Keep this data-informed prior experimental. Neither the two volumes nor the distal directions have separate field support.

## Development comparison
At [79ec438b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/79ec438b3c7162bbfc79413dcffeb2680d381b04) use all 21 registers. Freeze 13 published sequence grids. For Aira, Aniakchak, Askja, El Chichón, Mazama, Pinatubo and Taupō fit the same method once on each expanded fitting CSV. At Fuji reduce to one disjoint subtotal per section with incomplete packages as minima. These eight sequence grids are experimental. For the wider Mazama target some earlier falls may predate the climax.

Use the five [Novarupta packages](../../data/audits/novarupta-1912/LAYERS.md), named Tambora components and the additional fine scenario. Treat the unmeasured T at Cerro Negro and a possible late Taupō fall as scenarios. Askja C2ash has subset evidence. Kelud local units remain sensitivity cases. Corbetti, Al Madinah, Oldoinyo Lengai, Kīlauea and Sii Aks serve as one-field controls. Local beds need correlation before regional splitting.

Partition distinct coordinates of both input tables together with four recursive geographic folds. Refit the whole field on training sites, freeze it for all candidates, then estimate shares from training rows only. Separate outer challenges hold the farthest quarter of unique positions out of each split case. No buffer. Cases and maps informed development. This is not independent validation.

| Allocation | Mean absolute ln error, 2,833 exact phase rows | Within ×2 | Outer ln error, 556 rows | Resolved levels | Multiple loops | Vent outside | Inward ≥45° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant | 1.388 | 874 | 1.438 | 618 | 11 | 6 | 12 |
| Free radial and two directional scales | 1.385 | 865 | 1.385 | 608 | 11 | 32 | 11 |
| Profile | 1.383 | 883 | 1.464 | 603 | 6 | 6 | 14 |
| Directional | 1.357 | 883 | 1.416 | 602 | 4 | 7 | 17 |
| Anchored | 1.372 | 895 | 1.450 | 604 | 8 | 7 | 11 |

All allocations retain the same whole-bed prediction (0.962 mean absolute ln error on 330 exact companion totals). Directional gives 1.374 on 188 measured subsets. It satisfies 89/301 phase minima, 6/134 ranges and 71/93 ceilings. Only 31% of exact phase rows fall within a factor of two. Of 1,814 informative sections with positive lower-end sums, 1,018 exceed the full-data median and 479 exceed twice that value. This rules out exact reconciliation.

**Visual decision.** Inspect all 94 allocations at vent, regional and full extent. Count [turns](contour-naturalness.md) at 2% perimeter on 0.1, 0.25, 0.5 cm and doubling levels from 1 cm. The directional screen gives the same counts after doubling angular and radial interval resolution on the frozen surface. It removes all three enclosed lows of the free split and reduces levels missing the vent from 32 to seven. It also increases sharp bends, particularly around Taupō and El Chichón. Withhold Novarupta AB and CD and Aniakchak T3 for extreme reach. Spurr August borrows too much northern spread. Anchoring returns the Tambora F4 maximum to the vent but leaves a second high and introduces measured reversals at Mazama LPU and Taupō RnC. Withhold phases with fewer than three direct locations, including the ghosts. Inspect thinner diagnostic levels when 0.1 cm is absent. No automatic clearance or substitution of a publication product.

**Decision after review.** Prefer peak anchoring over the directional variant for the fixed-field experiment. It reduces sharp bends from 17 to 11 and retains the peak. It costs 0.016 in geographic log error, misses more outer observations and can introduce separate patches. The screen now withholds unsupported detached highs and enclosed lows, including trace levels. A direct witness must lie within that structure and support the relevant side of the threshold. Record sharp bends for inspection because winds can genuinely change. In the original 94 phase maps, these rules together with the earlier exclusions withhold 30 anchored maps. The remaining 64 still require visual judgement. A smooth August map at Spurr fails that judgement.

**Contour sensitivity.** Holding all fields fixed, multiply the diagnostic levels by $2^s$ for $s=0,0.25,0.50,0.75$. The counts of sharp turns are 11/10/14/10 for the free split, 17/10/9/10 for directional and 11/14/11/8 for anchored. That gives 45 turns in 2,299 resolved levels, 46 in 2,285 and 44 in 2,287 respectively. The 17 at the standard levels deserve inspection, especially at Taupō. The direction of the difference depends on level choice. Prefer anchoring for peak preservation and the standard contours without claiming a general gain in smoothness.

## Comparison with joint fitting

On the same training partitions, [joint fitting](joint-phases.md) accepts 22 of 64 folds. The other 42 lack direct spatial support for at least one phase. Match exact readings by case, fold, site and unit. Mean absolute natural-log errors follow.

| Held-out rows | Joint | Constant | Free | Profile | Directional | Anchored |
|---|---:|---:|---:|---:|---:|---:|
| Both feasible (655) | 0.771 | 0.968 | 0.976 | 0.959 | 0.942 | 0.942 |
| Joint unavailable (2,178) | — | 1.514 | 1.509 | 1.511 | 1.481 | 1.502 |
| All (2,833) | — | 1.388 | 1.385 | 1.383 | 1.357 | 1.372 |

Prefer joint fitting when supported and free to change the total. It gets 413/655 within ×2 against 292 for anchoring. Using joint wherever feasible and constant or anchored shares elsewhere gives 1.342 or 1.333 on all rows. These are fallback scores across folds with different total assumptions. Select anchoring only for the conditional question, with the visual exclusions above.

**Integrated route.** With training-only sequence predictions all 64 folds run. Retain all 22 original fits and their geometry. Replaying the 42 support refusals through `joint.fit` adds 2,178 predictions and 603 hits for **1,016/2,833** overall. Across the 70 phases of the nine full designs that need sharing, anchored versus constant has 8 versus 11 multi-loop levels, three each missing the vent, zero enclosed lows each and two versus five measured reversals. Sharp turns increase from 8 to 10 across 410 versus 402 resolved levels. Keep the exclusions above. No formerly supported field is displaced by this fallback.

## Later registers

Two registers reached main after the original comparison. Apply the same settings separately. At [Hudson](../../data/audits/hudson-1991/PHASES.md) use the expanded 127-position field across both falls, keeping five interim reports unresolved. The two northern ports cannot prevent phase I borrowing the southeast reach of II. The anchored fit misses all 22 direct measurements by more than a factor of two. At [Santa María](../../data/audits/santa-maria-1902/README.md) keep the signed whole sequence, both profiles at Las Mercedes within a single spatial fold and 31 undifferentiated beds as assumed totals. Anchoring gives 29/35 hits for P, 4/5 for A and 0/5 for S and R together. Withhold those sparse maps. Across all 23 registers, the anchored split gives 1.368 mean absolute log error and 928/2,900 exact phase hits.
