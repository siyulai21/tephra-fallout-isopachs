# What can separate phases tell us about the whole deposit?

**A combined volume can be identifiable even when the individual phase fields are not.** Where the phases were measured matters. In this synthetic test a second measurement of one named phase fixes the total volume without any complete proximal section. An incorrect phase label also gives an exact fit, with the wrong volume.

[Design](PLAN.md) · [All 28 results](ranges.csv) · [Calculation](../../benchmarks/phase_fields.py) · [From measurements to a field experiment](FIELD.md) · [Evidence across 31 targets](sources/README.md)

The [Novarupta experiment](novarupta/README.md) combines complete and truncated sections with isolated E and H readings. One ash layer became easier to predict nearby while four cumulative sections still escaped prediction. The [method note](novarupta/METHOD.md) shows how to condition on an observed total without assigning zero to missing layers.

The [spatial follow-up](winds/README.md) removes whole sectors and changes the wind between phases. With identical total thickness everywhere, changing the split between layers reverses the forecast comparison. A separate counterexample hides 31.2% of one phase’s volume from the survey.

The [distal survey experiment](distal/README.md) asks whether to measure one more total or one named layer at the same site. A correct name can mislead a model that assigns broad ash to the wrong phase. Letting either phase carry that ash helps some deposits and hurts others.

The [Pollena field comparison](pollena/README.md) withheld 15 geographic groups. Revealing parts of other sections helped at two southern sites in particular. Joint fields and a total field with spatially varying fractions gave similar whole-section scores. Check the [map and per-group gains](pollena/README.md#where-the-extra-information-helped) before generalizing.

The [St Vincent test](st-vincent/README.md) uses 58 sections with two early beds. Treating a known layer as part of the deposit beat using it as the sum. Whether it helped relative to leaving it out depended on the distance to the remaining sums. The [chart](st-vincent/gaps.svg) shows why larger gains can coexist with larger errors.

The target proposed by the founder is the **whole primary airborne deposit**. A proximal observer may distinguish a single layer where a distal observer sees only the combined bed. Use each observation for what it actually measures. In compatible bulk thickness units, for a defined event window,

$$
T_{\rm total}(x)=\sum_{k=1}^K T_k(x),\qquad
m_i=\sum_{k=1}^K H_{ik}T_k(x_i).
$$

Here $H_{ik}$ is one for a phase included in observation $i$ and zero for a phase outside it. An unreported phase contributes nothing to **that measurement**. Its local thickness remains unknown. A single cumulative bed has one row of ones. A measured subset such as F4 + F5 has one row selecting those two phases. An unknown subset cannot be coded this way without further assumptions.

## Try three readings

An ideal observer measures A at 5 km (31.068 cm), B at 10 km (8.069 cm), and the complete deposit at 50 km (1.358 cm). Take these as exact, using the unrounded numbers. Even with the true thinning scales supplied, all volumes from **0.5413 to 0.5838 km³** are possible. The generator has 0.5498 km³. Both endpoints satisfy all three observations.

![Two limiting solutions through identical A, B and total observations. Their phase A thicknesses at 15 km differ. A fourth observation there falls between the two.](extremes.png)

The solutions predict **4.205 and 8.581 cm of A at 15 km**. Now measure A there at 5.081 cm. This rules out both extremes and identifies the total in the assumed family. This extra reading was specified before computing the outcomes. It illustrates how to choose a useful phase measurement. It does not establish an optimal field location.

## The comparison

All four designs include the 50 km total. The second single-field calculation retains unpaired components as lower bounds and sums a complete pair once. Ranges below are in km³. The 10% intervals are deterministic allowances on each reported depth. No probabilities are attached.

| Other observations, distances in km | Phase labels, exact | Bounds only, exact | Phase labels, ±10% | Bounds only, ±10% |
|---|---:|---:|---:|---:|
| A5, B10 | 0.5413–0.5838 | 0.4908–46.9818 | 0.4871–0.6422 | 0.4418–51.6800 |
| A5 and B5 together | 0.5498 | 0.5498 | 0.4948–0.6047 | 0.4948–0.6047 |
| A5, B10, A15 | 0.5498 | 0.4908–46.9818 | 0.4948–0.6047 | 0.4418–51.6800 |
| A5, B10, total80 | 0.5498 | 0.5498 | 0.4871–0.6422 | 0.4418–9.9685 |

* **Information gain.** Both approaches cover the generator in all eight comparisons. Phase labels narrow the allowable volume range by at least 10% of the generator volume in five. When the observer has the entire pair at 5 km, simple addition already supplies all the information needed about the total here.
* **Sensitivity.** Two exact distal totals determine both coefficients of the sum. With 10% allowances, adding the 80 km total leaves the phase-aware range unchanged. The fast mode has almost disappeared by 50 km. Enormous near-vent amplitudes remain possible in the bounds-only comparison. Those upper limits describe a mathematical ambiguity, not plausible eruptions.
* **Two ways to fail.** Equating every unpaired thickness to the whole gives six infeasible systems. That is a deterministic failure control, not a simulation of the released noisy likelihood. In contrast, assigning the A15 reading to B gives a unique, strictly positive, exact solution of **0.5541 km³**, 0.78% high. The 10% version spans 0.4871–0.6238 km³. Wider bounds can cover truth while concealing a bad correlation.
* **Unknown shape.** Allow additional thickness $a[1-(r/4)^2]_+^2$ cm inside 4 km, with $a\ge0$. It vanishes at every observation but has positive integral for any $a>0$. Both upper volume bounds for this extension are infinite. Monotone thinning and perfect phase labels still leave the unsampled proximal region unconstrained in this direction. Physical information that limits amplitude or fixes shape would carry the upper bound.

## Why the answer changes

Each phase has a fast and a slow amplitude. At great-circle distance $r$ in km its thickness is $f\exp(-r/5)+s\exp(-r/25)$ cm. Multiply the measured thickness by $\exp(r/25)$ and plot against $u=\exp(-4r/25)$. A phase becomes a line $fu+s$ and the total is the sum of the lines.

* A5 and B5 together supply one value of the total line. The 50 km total supplies another. The two phase lines can still rotate in opposite directions about their observed points. The total line stays fixed.
* A5 and B10 are values of different lines at different arguments. One value of their sum leaves a free direction. For the two solutions shown, $(f_A,s_A,f_B,s_B)$ in cm are approximately (84.45108, 0, 10.08486, 10.00183) and (62.21198, 9.99267, 59.62426, 0).
* A second point on A fixes A. Subtract A at 50 km from the measured total there to get a second point on B. Alternatively two distinct totals fix the sum line. With A5 and B10 that also fixes both phase lines.

More generally let $M$ map phase coefficients to exact readings, $C$ sum the coefficients across phases, and $w$ integrate the sum. With a strictly positive feasible vector, a linear target is identified exactly when it vanishes on the null space of $M$. Equivalently, appending its rows does not increase rank. Otherwise a small move in either direction along an invisible perturbation leaves all readings unchanged and changes the target. A solution on a boundary needs a direct feasibility check. For the four correct exact designs above the ranks of $M$ are 3, 3, 4, 4. Appending $C$ or $w$ raises only the first to 4. This separates identification of the total from identification of every phase. Rank alone says little about precision.

## Verify and challenge the calculation

For a unit amplitude in cm, scale $L$ in km and spherical radius $R=6371.007180918$ km the volume weight in km³ is

$$
10^{-5}\int_0^{\pi R} 2\pi R \sin(r/R)e^{-r/L}\,dr
= 10^{-5}\frac{2\pi L^2[1+\exp(-\pi R/L)]}{1+(L/R)^2}.
$$

Minimize and maximize the weighted coefficient sum subject to nonnegativity and the observation intervals. Because all entries of the measurement matrix are nonnegative and all objective coefficients positive, a feasible system has an unbounded upper objective exactly when a column lacks any strictly positive coefficient in a finite upper constraint. Use this ray check alongside linear programming, enumeration of all full-rank active intersections and numerical quadrature. The [tests](../../tests/test_phase_fields.py) also verify a null direction, ranks, extremal predictions and the two failure controls.

Run `python -m benchmarks.phase_fields` from the repository root. Add `--output /path/to/new-directory` to regenerate the illustration and table. The column `covers` checks membership of the generator volume. `width_pct` divides interval width by generator volume and multiplies by 100. Missing endpoints are explained by `status`. Every run checks the numerical tolerances in the design. No network access or real deposit data are needed.

**Replay note, 17 December 2026.** One [automated replay](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/50017328157) printed `-0.0000` for the exact distal case using bounds. Moving the 50 km broad-component coefficient by one floating-point step reproduced a reversal of about 8 × 10⁻¹⁵ km³ between the two solves. For the displayed width, reversals up to 10⁻¹² km³ give zero. Larger reversals fail the check. The solver, endpoints, classification, independent vertex checks and archived table are unchanged.

17 December 2026 UTC. [Precalculation design](https://github.com/siyulai21/tephra-fallout-isopachs/commit/bcdf173aefcfa2165d199a73add8cc3724e846c3). A separate reader received only the design and neutral guide. Before comparison they derived the two-line argument and checked the exact solutions with standard-library arithmetic, intersections and quadrature. Their extrema, ranks, mislabel failure and compact counterexample agreed with the director's independent implementation. Private design and first reading SHA-256 digests are `88a362a383d66a3df9466b81ab718cc29dc3041a21a93d444b1043647c05acf0` and `fec209995d3bc32a50ffcacd0964537750e8b19601ac44049ae263c4b0b385d1`. These remain in session scratch if retained. Both calculations assume the same generator. The checks establish a development example only. The calculation took under one second without rendering on Python 3.12.14, NumPy 2.4.6 and SciPy 1.18.1. The algebra was the simplest check of why the phase assignments matter. A larger simulation would add little before specifying real sampling and preservation rules.
