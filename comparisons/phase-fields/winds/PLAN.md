# Can named layers at other sites improve a whole-deposit forecast?

Design fixed 17 December 2026 UTC, starting tree `949b4f4e390e9dbe9bacc0ca4055616e9341dedb`. Read the [field proposal](../FIELD.md), [Pinatubo evidence](../pinatubo/README.md), [radial calculation](../README.md) and [objective](../../../docs/research/PLAN.md). This is a controlled development experiment. No real station, release fit, protected outcome or fitted hyperparameter enters. The director has seen those earlier studies. Two specialists considered the design before outcomes, one given the comparison alone and one given the field proposal and Pinatubo. No simulations yet. Commit this design before generating outcomes.

## Physical target and hypotheses

Reconstruct the final bulk thickness in cm of two airborne phases A and B on a plane with level, intact surfaces. Their sum T is the primary target. A and B are generic labels. Use radius r in km and clockwise bearing θ from north. A unit lobe is

$$
g(L,d,b) = \exp[-r(1-b\cos(\theta-d))/L].
$$

For vent thickness H, its all-plane volume is $2\pi\,10^{-5} H L^2/(1-b^2)^{3/2}$ km³. Integrate **both** phases over the whole plane, including unsampled bearings. No cut at the survey edge, currents, density conversion or threshold truncation. This shape is a convenience for an exactly checkable volume. The [Paladio-Melosantos chapter](https://pubs.usgs.gov/pinatubo/paladio/index.html), Meteorological Controls, Figures 3, 6, 7 and 13, motivates changing winds and a later incomplete interval only. No physical constants are calibrated from this source.

A shared lobe model could transfer information about phase identity into a better total where winds turn. The benefit might come just from more information on depth, or from making the generating physics part of the prior. Forecasts could fail with different transport, mistaken labels or incomplete windows. Test the following final truths. Here g defaults to b = 0.65 and angles below are degrees.

| World | Definition |
|---|---|
| aligned, turned, opposed | $A=52g(6,0)$ and $B=28g(12,d)$ with d = 0, 90 or 180 respectively |
| oblique | $A=52.2g(7,17,0.58)$ and $B=37.8g(11,128,0.71)$ |
| broad | As turned but replace 10% of B's vent depth with a third lobe of L = 36, d = 90 and the same b, still belonging to B |
| recombined | Exactly the turned T. Use the A fraction from the pair $52g(12,0),28g(6,180)$. A deliberate violation of the two-lobe linkage |
| swapped | Turned with the wrong proximal names in sectors 2 and 3. Keep amounts unchanged |
| early | Turned with all distal training readings made while only half of B was present. Pass these as complete. Always score the final bed |

Also construct two observationally indistinguishable splits. In turned transfer $0.4 q(r) B$ from B to A where $q=\min(1,\max(0,(r-11)/15))$. Keep the simulated measurements and forecasts fixed. Check equality of all totals and observed parts, and the implication for distal B and phase volumes. This alternative need not belong to either model.

## Survey fixed independently of the deposits

* Eight sectors j = 0,…,7 centred at 45j degrees. Fold f = 0,…,3 removes both sectors 2f and 2f+1 completely. Train on the other six central rays. Observe **one named layer** at 5 and 11 km on each ray. In mask 0 observe A on even rays and B on odd rays. Mask 1 reverses the assignment. On even rays also measure an undifferentiated distal thickness, at 26 km if j is divisible by 4 and 38 otherwise. Each fold trains on 12 proximal and 3 distal readings, unless explicitly using a subset. Never combine masks.
* Predict unseen final sections on the two missing rays and their ±10° neighbours at 5, 11, 26 and 38 km. There are 24 targets per fold. Give equal weight to each radius, ray, sector, fold, mask and repeat within each world. No readings of any type in the withheld sectors enter fitting or screening. Only the query coordinates may enter prediction.
* Four noise realizations n = 0,…,3. Multiply the physical quantity by $\exp(0.25 \Phi^{-1}(u))$. For ASCII `winds/n/j/r` substituting decimal integers without padding, read the first 4 SHA-256 bytes as unsigned big-endian k. Set u = (k+0.5)/2³². Share errors across arms, folds, worlds and masks at the same location. Each measured value is the only report at its section. No detection limit or rounding. All targets are noise-free truths. These designed tests with reused errors and overlapping folds do not give independent eruptions or significance levels.

## Matched models

The library has 16 unit lobes (8 headings at 45° increments and L = 6 or 12). Use ordered pairs u,v with replacement, and H = 48, 80 or 128 cm. For each i define $T_i=H(0.65g_u+0.35g_v)$. For each j use the corresponding 65% lobe's **spatial** fraction or its complement with equal probability. Denote this entire fraction field by $S_j$. The vent fraction is fixed within a draw, the local fraction varies. Use uniform independent priors over headings, H and scales. Rerun the four leading comparisons with probability 0.2 instead of 0.5 for each long scale. Retain duplicates with their prior mass.

Enumerate exactly. The predicted phase readings are $T_i S_j$ and $T_i(1-S_j)$ and a total reads $T_i$. At each retained reading use independent normal error of SD 0.25 on natural log thickness. Sum thickness before taking logs. No row-specific reallocation. The following eight fits use the same survey in each of 256 fold × mask × repeat × world combinations.

| Fit | Training information and meaning |
|---|---|
| joint | One pair generates both T and S. Both layer assignments are allowed. |
| free | Draw the fraction pair independently of the total pair, with the same two marginal priors as joint. One share field for the entire map. |
| anonymous | As joint, but hide the names. Average the two possible label likelihoods **for each proximal ray** with equal weights. Each possibility uses both sites on that ray together. |
| distal | Cumulative-only reference. Use the three distal readings alone. |
| proximal | Joint without the distal measurements. |
| bound | Keep distal data. For each proximal value y multiply by $\Phi((\log T_i-\log y)/0.25)$. A soft lower constraint, not a normalized sampling law for selected layer depths. |
| naive | Enter the visible phase depth as a whole thickness. Failure control for the minimum-as-point convention, without fitting the released model. |
| full | Give the true final total at every training site, with the same noise, once. A data-rich reference. |

For early, full also repairs the distal time window. Apply the alternative scale prior to joint, free, anonymous and distal only. The difference between joint and free is **prior dependence**. Rewriting an identical prior in terms of total and fractions must leave predictions unchanged.

## Scoring and decisions

1. Primary endpoint is mean continuous ranked probability score (CRPS) on natural log **latent total** at the 24 targets. For a finite predictive distribution compute $E|X-x|-E|X-X'|/2$ with independent copies. Smaller is better. Also retain median-map absolute and signed log errors, 5–95% coverage and width in log units, proximal and distal errors separately. For joint and free score absolute error of the posterior mean A fraction in percentage points. The named quantity can be wrong even with an accurate sum.
2. At 1 and 10 cm measure the intersection over union of the true and pointwise median total footprints. Integrate squared radial intersections and unions over angle. Average the two scores equally only after retaining each. Record relative absolute error of the integral of the pointwise median T map. Separately compute the exact median, central 90% interval, truth inclusion and CRPS of integrated coherent fields using the analytic whole-plane volumes. Distinguish this interval from pointwise uncertainty and from integration error.
3. For each world compare joint to free, anonymous and distal. A convincing advantage over a comparator **in this experiment** requires at least 0.01 lower mean log-thickness CRPS, positive improvement under each mask, improvement on ≥3 of 4 folds and a positive mean after removing any one fold, under each scale prior. Report loss reversals against those comparisons. Contrast turned and opposed to aligned. A claim extending beyond exact library examples must also survive oblique and broad. Keep volume and contour verdicts separate. Flag a mean coverage drop >5 percentage points, mean absolute relative volume error increase >0.05 or mean overlap loss >0.02 even alongside a score gain. Report all worlds and controls. No promotion on simulation alone.

## Numerical and reproducibility controls

* Check weights and log arithmetic, the tilted ellipse area identity, 1 cm over 1 km², global label exchange, direct versus factored layers and equal total posteriors without phase information. Verify that ratio-only proximal information cannot move the independent model's total given distal data. Perturb excluded sections and check training invariance. Compare a small case by separate enumeration and seek informed critique.
* Reduce posterior weights over fraction choices before computing totals. Use the lower weighted quantile. For increasing radius each total decreases strictly, so find each draw's contour by bisection (error below 10⁻⁷ km), then take its weighted median radius. Check map integration by Gauss–Legendre quadrature in u with r = 25u/(1−u) and periodic equally spaced bearings beginning at north. Compare 32 radial × 48 angular to 64 × 96 nodes. Compare 96 and 192 angles for contour area. Verify fine-grid single-field integrals against analytic volume within 10⁻⁵ relative. Numerical acceleration must preserve the median or resolve the cell on the full support.
* Flag any fit changing in median-map volume by >0.005 of true volume or overlap by >0.005 under refinement. Repeat flagged comparisons at twice the finer resolution, report counts and keep unstable results provisional. Score no failed fit as a success, exclude no failed case silently. Preserve the full roster, checks, runnable implementation and a human-facing illustration comparing the same turned and recombined totals. Report material departures with timing. Limit this to local CPU and modest scratch space, one numerical thread per worker. Reconsider the amount of computation if a full replay exceeds ten minutes.
