# Can the full marginal tails settle Enco at 100 km³?

[Registered calculation](design.md) · [All disk comparisons](comparison.csv) · [Recomputed moment orders](orders.csv) · [Both probability filters](filters.csv) · [Population implications](populations.csv)

**No.** Using the full lognormal tail at every location tightens the upper bounds for both revised transport models. At 100 km³ the probability of exceeding this threshold remains between 0.9974% and 20.30% under planar normalization, and between 0.05644% and 17.48% under tapered advection. Each range crosses the 2.5% criterion for placing a 97.5th percentile. The original model's probability exceeds 4.38%, so its 97.5th percentile is above 100 km³.

We can distinguish numerical uncertainty in solving an inequality from uncertainty about the event itself. On the finer disk mesh the limiting upper value from that inequality lies between 20.2668% and 20.2937% under normalization, and between 17.4517% and 17.4794% under tapering. Even exact solution of this same inequality on this mesh would leave the question open. Improving the spatial approximation or using dependence between locations may help.

The Enco data are the 42 historical point readings, including the one minimum entered at its stated value. The models use the same source position, continuation settings and covariance family as the [previous comparison](../enco-moments/README.md). All 225,792 components enter the calculations. Each volume integrates a coherent field over Earth. The inequalities do not identify the eruption’s geological volume.

## Why an accurate ceiling can still leave the probability uncertain

![Model-independent example of a probability ceiling and three different exceedance probabilities below it](crossing.png)

Consider two possible contributions in km³, $\exp(0.2+0.6Z_1)$ and $\exp(-0.4+1.1Z_2)$, where $Z_1,Z_2$ are standard normals. The [paired controls](paired.csv) share these two marginal distributions. In one case the two Gaussian deviations agree, in one they are independent and in one they have opposite signs. The chance that the sum exceeds 10 km³ ranges from about 0.78% to 2.34% across these examples. Their common marginal upper bound is about 7.34%. The numerical bracket around that common upper bound lies entirely above the true probabilities.

For an exceedance event of probability $q>0$, the expected volume **contributed by that event**, $E[V\mathbf1_{\{V>T\}}]$, is greater than $qT$. At one place the greatest contribution from any event of probability $q$ comes from the highest $q$ fraction of the marginal thickness distribution. Summing those contributions over the whole disk gives an upper function $H(q)$. The largest allowable probability lies no farther than the crossing with $qT$. Each marginal is permitted its own most favourable event. In an actual draw the places have to share one event.

The [derivation](design.md#marginal-rearrangement) gives the exact argument. Each mixture component is treated separately. The upper function is concave. A secant gives a lower endpoint for its crossing and a tangent gives an upper endpoint. The secant supplies **no lower bound on the true probability**. All occurrence lower bounds below instead use the earlier [Gaussian sector calculation](../enco-moments/lower.csv). Upper values take the stronger of the moment and tangent inequalities within each component before averaging over posterior weights.

## Which probabilities separate?

| Threshold | Original lower bound | Normalized probability range | Tapered probability range |
|---|---:|---:|---:|
| 100 km³ | 0.04382 | 0.009974 – 0.2030 | $5.644\times10^{-4}$ – 0.1748 |
| 10,000 km³ | 0.01878 | $6.702\times10^{-4}$ – 0.01276 | $1.399\times10^{-5}$ – 0.002807 |
| 1,000,000 km³ | 0.01360 | $3.055\times10^{-5}$ – $7.317\times10^{-4}$ | $7.925\times10^{-8}$ – $3.789\times10^{-5}$ |
| Earth volume | 0.002413 | $8.528\times10^{-12}$ – $1.239\times10^{-9}$ | $3.564\times10^{-20}$ – $1.075\times10^{-13}$ |

The original probability exceeds both revised probabilities at the three largest thresholds. Both revised models place the 97.5th percentile at or below 10,000 km³. The Earth-volume comparison also establishes a larger probability under normalization than under tapering. The same ordering is **unresolved at one million km³**. The normalized lower bound is about 81% of the tapered upper bound. The [earlier seven-order study](../enco-moments/README.md) established the same orderings, with wider ranges. The 32-sector lower bounds in that study dominate the earlier [24-sector full-posterior results](../continuous-volume/full.csv) at the three common thresholds.

The original model has only occurrence lower bounds in this comparison. The two revised laws use the same 2,048-cell disk as the earlier seven-order calculation. Each table lower value is rounded down and each upper value up. Earth volume means the volume of a sphere of WGS84’s surface area, approximately $1.08321\times10^{12}$ km³. This stress threshold concerns extrapolation. None of the values is a tail probability estimate.

## What survives the selection rules?

The first filter keeps a descending prefix through mass 0.99999, with at least 96 components. The second filter drops weights at or below $10^{-8}$ after renormalization within the prefix. The table shows both losses as parts per million of the model's own full posterior. The second loss is additional.

| Transport law | Prefix count | Final count | First loss | Additional loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Original | 41,292 | 31,715 | 9.999 | 40.745 | 50.744 |
| Planar normalization | 40,378 | 31,096 | 9.999 | 39.361 | 49.359 |
| Tapered advection | 43,199 | 31,942 | 9.999 | 43.365 | 53.364 |

Each [reconstructed selection](../../../benchmarks/wrapped_angular/enco_filters.py) agreed with both the native screen and the scalar conditioning calculation. The maximum total variation difference was below $2.73\times10^{-15}$. The original sorted weights agree with the signed posterior and the [earlier final counts and masses](../enco-tail/enco-screen.csv) agree for all three laws.

An event with full probability between $L$ and $U$ has conditional probability in $[\max(0,L-\delta)/(1-\delta),\min(1,U/(1-\delta))]$ after removing mass $\delta$. Use the first loss for the prefix and the total loss for the final retained set. After each filter the original probability still exceeds both revised values at the three largest thresholds. The 97.5th percentile conclusions remain unchanged. The ordering between revised probabilities at Earth volume no longer follows from this transfer. The possible omitted mass exceeds the entire lower bound for the normalized law. [Direct archived bounds](../continuous-volume/retained.csv) for the original retained mixture are stronger at the three largest thresholds and agree with these conclusions. The transfer applies to idealized restrictions of the point posterior and cannot bound the discrepancy in a Monte Carlo estimate of a quantile.

## Numerical resolution and controls

At 100 km³ the finer set of tangents gives a probability ceiling of 0.51272 on the 512-cell disk and 0.20294 on the 2,048-cell disk for normalization. The corresponding values under tapering are 0.50300 and 0.17479. In comparison the earlier seven-order upper bounds on the finer mesh were 0.21957 and 0.19215. These changes reflect the strength of the inequalities. No observations or model parameters were changed.

At 100 km³ and 2,048 cells the tangent-to-secant ratio is below 1.0016 for both models. On this same mesh at Earth volume the new upper bounds are smaller than the earlier ones by factors of 2.85 and 4.69 respectively, though the tangent-to-secant ratios reach 1.044 and 1.123. The score spacing of 0.25 improved or matched every bracket obtained with spacing 0.5. The maximum mixture log gap fell from 0.36453 or less to below 0.11546.

The exact identity for a deterministic log thickness uses $G_0(q)=q$ and the limiting tangent at one has slope one. If every contribution is deterministic and their sum equals the threshold, the strict exceedance probability is zero. The possible extension to bounded readings in the final section of the design uses $qT$ and the strict inequality only for $q>0$. It has not been evaluated here.

All 112 evaluations of the earlier orders agree with their published controls within $4.4\times10^{-12}$ in log units. The coarser set of tangents was weaker than the best order by more than $10^{-10}$ log units on 8,639 component, law, mesh and threshold combinations. The finer set had no such cases. The code keeps the minimum within each component.

On each score grid there were 2,592 component comparisons with an implicit crossing below the first positive score probability. Of these, 2,572 were at Earth volume. The remaining 20 were at one million km³ for tapering on the finer spatial mesh. For each law, spatial mesh and threshold the unresolved terms together contributed at most $2.67\times10^{-229}$ to the probability ceiling. Their lower endpoints remain zero. Upper calculations increase tiny positive relative moments to $\exp(-700)$, while secants use zero there. A bound using the derivative of the log normal CDF controls cancellation in near-constant marginal tails. The arithmetic remains subject to rounding.

The [independent checks](../../../benchmarks/wrapped_angular/enco_rearrangement_check.py) include scalar root solves in normal-score space. The [isotropic controls](isotropic.csv) use the exact lognormal whole volume $100\exp Z$ km³, the integrated pointwise ceilings on both meshes and all six thresholds. The upper bound at 100 km³ is one although the true probability is exactly one half. The [reduced controls](reduced.csv) use two independent positive disk rules on an 882-shape wrapped prior, with repeated positions and a minimum treated as a point. Every direct quadrature result lay below the corresponding disk ceiling. These checks cannot certify floating-point arithmetic on the full case.

The very wide and very narrow synthetic controls include crossings below the first positive grid point. At a ratio of scales spanning 900 log units the finite tangent can also be weaker than the seven-order bound. The comparison retains these failures. The combined bound can only improve or match the previous one.

## Reproduce

Restore the [frozen historical inputs](../enco-tail/reproduce.md#restore-the-frozen-evidence), keeping the current code and setting the single-thread environment. Then run

~~~sh
python -m benchmarks.wrapped_angular.enco_filters --root "$old" \
  --case mocho-enco --output "$out/rearrangement"
python -m benchmarks.wrapped_angular.enco_rearrangement_check --output "$out/rearrangement"
python -m benchmarks.wrapped_angular.enco_rearrangement_study \
  --root "$old" --output "$out/rearrangement"
python -m benchmarks.wrapped_angular.enco_rearrangement_plot \
  --paired "$out/rearrangement/paired.csv" --output "$out/rearrangement/crossing.png"
python -m pytest -q tests/test_enco_filters.py tests/test_enco_rearrangement.py tests/test_enco_rearrangement_study.py
~~~

The full comparison checkpoints one transport law and mesh at a time in the output’s parts directory. Add --resume to that command to reuse complete checkpoints with matching inputs and computation sources. The log-domain code is [here](../../../benchmarks/wrapped_angular/enco_rearrangement.py). The single-thread comparison used about 304 CPU seconds, the independent checks 4.8 CPU seconds and the filter reconstruction 20 CPU seconds.
