# Can a gradual change in local costs reverse the result?

**Yes on one coarse pair, but only when the price can rise from 1 to 2 within about 9.68 km.** Requiring that rise to take at least 10 km preserves the advantage of fitting the saturation event on all eight tested pairs. A single grid permits a reversal up to 24.50 km. Neither resolution mean nor the old pair admits one, even with no spatial restriction. These are properties of the sampled **artificial** error maps. The distances are not estimates of a natural correlation length.

[Underlying comparison](DISTANCE.md) · [Exploratory design](SMOOTH-PLAN.md) · [Analysis](../../../../../benchmarks/wrapped_angular/lattice_smooth.py) · [Independent checks](../../../../../tests/test_lattice_smooth.py)

![A shared cost map and two separate maps yield opposite decisions at 10 km](distance.png)

The left panel shows one calculated price map for coarse pair 1 at a 10 km minimum transition distance. The star is the vent. Dot area is proportional to the absolute local **net** change in classification error area at a sampled position, before multiplying by the price. The background shows the price on the projected disk. The right panel holds the same table of case weights `300,021,003,120` throughout. Each curve maximizes cost again at every tested distance. Segments connect values spaced 0.25 km apart.

**Why the distinction matters.** At 10 km the two separate optima give −76.034 and +112.376 equivalent km². Their mean is +18.171. The best common map gives −2.540. One loss function has to evaluate both shifts to assess a single spatial preference. Changing it after moving the sample points overstates what that preference could do. This illustration was selected after the search.

## A spatial bound with no prescribed direction

Use one price function w across all grid points, shapes and layouts in a comparison. Require `1 ≤ w ≤ 2` and `|w(x) − w(y)| ≤ distance(x,y)/h` on the same equal-area disk as the [nearest station test](DISTANCE.md). The positive distance h is in km. A larger h imposes a stronger restriction. The function can increase and decrease. It need not attain both endpoints or be differentiable. The unrestricted comparison corresponds to h = 0. We charge a missed or an extra km² equally.

Apply the same case weights to each shift and average within pairs. Optimize over every table retaining uniform shape and layout margins. A fixed price map gives a linear objective in those weights, so the same [415 tables suffice](LOSS.md#why-the-search-is-exhaustive). A tie is possible if the largest change is nonnegative, since the unit-price change is strictly negative and prices can be mixed.

| Minimum transition distance h | Largest paired change (km²) | Largest individual new shift change (km²) |
|---:|---:|---:|
| 1 km | +32.992 | +128.103 |
| 5 km | +27.130 | +127.154 |
| 10 km | −2.540 | +112.376 |
| 30 km | −135.624 | −28.482 |
| 100 km | −311.536 | −205.048 |

The family maxima may use different members. Over pairs the only table and member allowing a tie without smoothing are `300,021,003,120` on coarse pair 1. Its boundary is between **9.6824893 and 9.6824894 km**. Seven single-shift combinations survive the same initial screen. Their largest boundary is between **24.4950726 and 24.4950727 km**, on seed 389017992 with that same table. These extra digits document the discrete check only. Even an unrestricted map leaves a saving exceeding 777 equivalent km² across these comparisons under equal case weights.

## Why the bounds hold

1. Combine contributions at every common point. Drop zero totals. Call the positive signed masses pᵢ, the magnitudes of the negative ones nⱼ, their totals P and N, and the unit-price change D = P − N. Without a spatial restriction the maximum is U = D + P. If U < 0, all admissible maps already give a saving.
2. Write the additional price as a height divided by h. For positive sites let the heights be xᵢ, for negative sites yⱼ, each between 0 and h. The cross constraints `xᵢ − yⱼ ≤ dᵢⱼ` suffice to supply a **lower** bound on the maximum. Extend by taking the maximum of zero and all cones `xᵢ − distance(site i, location)`. This field is 1-Lipschitz, bounded by h, at least xᵢ on positives and at most yⱼ on negatives. It attains at least the proposed cost. A feasible map satisfies the same cross constraints, so reducing the problem this way loses nothing.
3. Match any amount of positive mass to negative mass, with nonnegative flows fᵢⱼ up to those endpoint capacities. A matched unit foregoes at least `1 − dᵢⱼ/h` of the unrestricted increase. Write F for the total matched mass and C for the sum of flow times distance. The cost cannot exceed **U − F + C/h**. A greedy pairing can give a loose bound. If F > U, any h larger than C/(F − U) precludes a tie.
4. For example, give two positive unit masses coordinates 0 and 3 and three negative ones coordinates 2, 5 and 20 on a line. Greedily taking the distance-1 edge first leaves the distance-5 edge. At h = 5 this permits +0.2. Reassign the first match and use two distance-2 edges to obtain an upper bound of −0.2. The height field with both positive heights 2 and all negative heights zero attains it.
5. The calculation uses common integer units for areas and rounds distances **down** in steps of 10⁻⁹ km, using integer square roots of scaled squared separations. A successive shortest path calculation uses both new assignments and reassignments. At every retained optimum, the code checks both capacities, all height inequalities and exact equality of the two objectives on the rounded problem. Heights remain feasible lower witnesses at exact distances. Allowing one more length unit per matched mass raises the upper bound by at most F units divided by h. At the rounded tie, the same flow gives an upper endpoint at most F/(F − U) length units farther. This bounds the original threshold without trusting a floating optimizer.

For each fixed h, skip a candidate only if a valid upper bound is worse than a feasible result already obtained. The first bound is U. A feasible matching using upward-rounded distances can tighten it. Check the largest surviving upper and lower values separately. For the tie search, evaluate every case with U ≥ 0. A check using independent linear programs, with no shortest path solver, reached the same conclusions. Discrete optimization precision cannot control variation over untested quadrature rules or recover information discarded by thresholding.

## Replay

The [plan](SMOOTH-PLAN.md) followed the unrestricted finding. Its local SHA-256 before smoothing was `f6881aad846a9731372c48c1dac47bb37ed0b399b930ae6c2e09b16e193138d2`. The Git copy followed the calculation. The examples, independent counterchecks and plot are retrospective.

~~~sh
python -m benchmarks.wrapped_angular.lattice_smooth
python -m pytest -q tests/test_lattice_smooth.py
python -m benchmarks.wrapped_angular.lattice_spatial_plot results/price-comparison.png
~~~

Use a fresh figure path under an existing directory. Expect 3,320 pair checks and 6,640 individual shift checks. With both resolution means and the historical pair there are 11,205 table comparisons. The [figure program](../../../../../benchmarks/wrapped_angular/lattice_spatial_plot.py) evaluates the same cone construction directly at all 218 nonzero positions. These prices target observed errors. For a new study, specify prices from independent evidence before opening any scores and keep that map fixed over quadrature replicates. A useful challenge is to repeat the comparison with losses tied to a specified receiving area, with no access to the sign of the errors.
