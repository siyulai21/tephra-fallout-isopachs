# Does scaling 25 Plinian component readings explain the Campanian distal misses?

[Plan](PLAN.md) · [Bounds](BOUNDS.md) · [Decision rule](DECISIONS.md) · [Replay](REPLAY.md) · [Held-out sources](../campanian/)

**No tested common multiplier brought a high reading inside the forecast interval.** The model did respond. Doubling the selected thicknesses raised the estimated chance of a bed reaching the reported thickness at 20 of 21 distant sites, with differences resolved under the numerical checks. All 20 original high misses still lay above the forecast. Fourfold correction left 19 above and one unresolved. The only covered reading at either multiplier was a Black Sea core already inside its interval.

We revisited a known discrepancy in [one historical Campanian Ignimbrite fold](../campanian/). The historical fit used 31 lower limits at their stated values. Of those, 25 represent the Plinian pumice fallout component below the ignimbrite. If they exclude other airborne ash, the model may be fitting too little total fallout. We multiplied **only those 25 training readings** by the same factor from one to four and recomputed each forecast using the full joint likelihood. This assumes their reported component represents between a quarter and all of the total at each site. No field evidence fixes that range or a common fraction. We left six other minima unchanged. The [row roster](roster.csv) includes every exclusion.

![Twenty high misses persist at almost every fixed multiplier. At fourfold correction S2-Russia16 becomes unresolved. Only the Black Sea record remains covered. Three full-range decisions are open.](decisions.png)

## How the forecasts changed

For a given report, the exceedance probability is the chance that one new bed at the recorded location would be at least that thick under the fitted model. Below 2.5% the reported thickness lies **above** the central 95% interval. Between 2.5% and 97.5% it is covered. We require strict separation of the entire numerical bracket. None of the readings lay below its forecast interval.

| Training multiplier | Above | Covered | Open |
|---|---:|---:|---:|
| Historical approximation at ×1 | 20 | 1 | 0 |
| Full likelihood at ×1 | 20 | 1 | 0 |
| Full likelihood at ×2 | 20 | 1 | 0 |
| Full likelihood at ×4 | 19 | 1 | 1 |
| Throughout ×1 to ×4, registered rule | 17 | 1 | 3 |

Each main calculation used all 225,792 labels and the 130 observations retained in that training split. The 55 held-out reports and 35 buffered rows stayed outside the fit. The 21 targets are the held-out measurements beyond the training radius. Across the [65 fixed multipliers](nodes.csv), 1,299 of the 1,365 site comparisons were high, 65 were covered and one was open. Repetition at different settings adds no new independent field evidence. None of the 21 unshifted full-versus-archived differences excluded zero in this experiment. The [dedicated unshifted Kostenki test](../kostenki/unscreened/) estimates a narrower range under a separate error budget.

| Record | ×1 | ×2 | ×4 | Primary full range |
|---|---:|---:|---:|---:|
| S2-Russia16, compiler entry | 1.370–1.542% | 1.870–2.055% | 2.250–2.521% | 0.963–3.224% |
| P06-K14, Kostenki mean | 1.081–1.258% | 1.650–1.846% | 2.093–2.377% | 0.738–3.039% |
| P06-B5, Borshchevo wall | 0–0.117% | 0–0.139% | 0–0.196% | 0–0.250% |
| BSC_721, Black Sea bed | 88.722–89.017% | 90.459–90.721% | 91.325–91.701% | 85.793–93.734% |

Exceedance probabilities are rounded outwards. These are simultaneous numerical limits for fixed models. The full-range column bounds every setting, including those between grid points. At both ×2 and ×4 the 18 anonymous compiler entries, Kostenki and the Black Sea site had positive differences from the full ×1 forecast. Borshchevo alone had an unresolved difference at both settings. Increasing survival can reduce the discrepancy for a high reading and worsen it for a reading already in the opposite tail. [Row comparisons](nodes.csv) · [Counts](populations.csv) · [Change checks](witnesses.csv)

## What holds between tested multipliers?

We bounded each probability continuously using the [Gaussian curvature argument](BOUNDS.md), first retaining the common intercept and then ignoring that improvement. Both calculations give the same decisions. Seventeen compiler entries remain high and the visible marine bed remains covered. The [three open cases](envelopes.csv) differ.

* **S2-Russia16** has a main bracket spanning the 2.5% threshold at ×4. The independent computational check at ×4 places this probability between 2.329% and 2.419%. Its interval overlaps the main calculation. As [planned](PLAN.md), the control does not replace the primary bracket.
* **Kostenki 14** is high at every directly evaluated multiplier. The assumptions used to interpolate between them still allow values on both sides of the cutoff in the bound.
* **Borshchevo 5** lacks a positive extrapolated lower bound for the exceedance numerator in all 64 cells. The [conservative rule](DECISIONS.md) keeps the decision open. The separate one-sided upper bound is below **0.250%** with the intercept and **0.263%** with the wider curvature allowance. Both imply a high miss throughout. A missing lower bound here has no bearing on that inequality.

Thus the mathematical inequalities alone retain at least **18 of the original 20 high misses** for any common multiplier in the range. They also hold if the multiplier is assigned any prior on that range independent of the rest of the model before conditioning. Prediction then averages the fixed-multiplier probabilities with nonnegative weights proportional to the prior times the training evidence. This leaves at most two possible exceptions. Neither is a demonstrated reversal.

The training data can change the relative weights considerably. In a descriptive comparison chosen after the main results, dividing the [training likelihood](evidence.csv) at ×2 by that at ×1 gives **9.51–9.75** after integrating over the original model parameters. The same ratio at ×4 is **0.069–0.072**. These are likelihood ratios for the assumed component model. They do not estimate the missing material or prove the existence of a second layer. No test response enters these ratios.

## What the comparison can establish

This is a retrospective diagnostic of a scoring choice. Eighteen of the 21 records come from the same anonymous compilation. The two named land records share citations and are different quantities. [Borshchevo](../borshchevo/) is a 12 cm wall exposure in an area with frost disturbance. [Kostenki](../kostenki/) is an inherited 1.4 cm section mean. We used the historical one-bed forecast for both. The separate tests of averaging, position and rounding cannot be combined automatically with the shifts here. The 0.1 cm marine record uses the visible bed once. See the [source audit](../campanian/) before interpreting any one reading as primary thickness.

An explanation based solely on one common missing fraction for these 25 lower limits is insufficient under the stated model. Different fractions across sites, source mixing, separate dispersal fields for phases, local preservation and errors in the data or model remain possible. The calculation leaves the catalog and published forecasts unchanged.

## Numerical checks

The [two routes](controls.csv) have overlapping simultaneous intervals in all 66 comparisons, including all three training likelihoods. Each comparison was informative. The primary route used 32,768 pairs per multiplier and the direct route used 65,536 pairs at each of three settings. The 95% Monte Carlo statement covers 1,496 quantities jointly under independent ideal uniforms and exact arithmetic. It applies before the numerical checks and concerns simulation error, conditional on this fixed likelihood and the observed reports.

Some tiny proposal probabilities rounded to zero. The largest summed absolute discrepancy of the cumulative label increments against the extended-precision reference was below $5.84\times10^{-13}$. The largest mass in zero-width intervals under that reference was below $4.73\times10^{-14}$. The reference itself also underflowed for individual labels. The [recorded diagnostics](nodes.json) retain these counts. No sampled likelihood ratio underflowed. The widened limits allow for proposal discretization and the specified floating-point sensitivities. They leave uncertainty from the floating-point calculations themselves. See [replay instructions](REPLAY.md), [group checks](groups.csv), [continuous cells](cells.csv) and the [receipt](receipt.json).
