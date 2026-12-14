# Can spatial interpolation distinguish Enco's extreme-volume tails?

[Registered method](design.md) · [All thresholds](decisions.csv) · [Pairwise comparisons](ordering.csv) · [Previous calculation](../enco-rearrangement/README.md)

**At one million km³, Enco's original model assigns at least 42 times as much probability to a larger volume as the normalized model. The normalized model assigns at least 5.97 times as much as the tapered model.** The previous spatial calculation could not separate the last two probabilities at this threshold. The same ordering holds at the volume of Earth. These extreme thresholds probe a failure of the statistical model. They do not represent plausible geological alternatives.

At 100 km³ the strongest probability ceilings fell from 20.30% to **7.22%** for planar normalization and from 17.48% to **4.49%** for tapered advection, rounding upwards. Both still exceed the 2.5% criterion, and both lower bounds lie below it. The 97.5th percentile therefore remains unresolved relative to 100 km³ for both alternatives.

![Comparison of volume exceedance bounds across the four thresholds and spatial estimates](limits.png)

## Probabilities for the complete model

The historical [Enco input](../enco-tail/reproduce.md#restore-the-frozen-evidence) has 42 fitted readings, including one reported minimum used as a point. The target is the **continuous integral** of a coherent field on the authalic disk for a draw from the complete posterior. Each model uses its own likelihood weights. The original transport here is the crosswind-polar fallback at zero local support. No component filter, sampled completion or finite field bank enters. Numerical confidence intervals for a fixed integration rule would answer a different question.

The entries are probabilities of strict exceedance, rounded outwards from the calculated bounds. The original column uses the registered [sector lower bounds](../enco-moments/lower.csv) with only the unit upper bound. Earth denotes the sphere with Earth's surface area, about $1.0832\times10^{12}$ km³.

| Threshold in km³ | Original, at least | Planar normalization | Tapered advection |
|---|---:|---:|---:|
| 100 | 0.043827 | 0.0099744 to 0.072118 | 0.00056446 to 0.044879 |
| 10,000 | 0.018783 | 0.00067028 to 0.0066334 | 0.000013998 to 0.00073984 |
| 1,000,000 | 0.013605 | 0.000030558 to 0.00032198 | $7.9254\times10^{-8}$ to 0.0000051177 |
| Earth | 0.0024137 | $8.528\times10^{-12}$ to $7.5629\times10^{-11}$ | $3.5649\times10^{-20}$ to $2.795\times10^{-16}$ |

At 10,000 km³ each alternative is below the original. The two alternatives still overlap. At 100 km³ no pair separates. The original lower bound falls short of the tapered ceiling by about 0.001051 in probability. The original 97.5th percentile is above 100 km³. Both alternatives have 97.5th percentiles at most 10,000 km³. These threshold comparisons imply no ordering of the entire distributions.

The [expectation bounds](expectations.csv) are 1,410.8 to 2,677.4 km³ under normalization and 2.414 to 14.76 km³ under tapering. Upper limits decreased by factors of about 5.60 and 4.25 relative to the previous 2,048-cell bounds. Very large expectations can be due to rare events. Their separation cannot decide the outstanding percentile question.

## How much could tighter numerical solution change?

On the finest spatial mesh the **limiting probability ceiling** for 100 km³ from the marginal inequality lies between 7.1918% and 7.2118% under normalization, and between 4.4688% and 4.4879% under tapering. These ranges concern the solution of an inequality. The model's actual exceedance probability may be much smaller. Refining the normal-score grid alone on this mesh cannot bring the ceiling below 2.5%. Even the smaller endpoint under tapering still exceeds the original 32-sector lower bound. More information about spatial dependence or tighter spatial bounds would be needed to settle these comparisons.

All eight trials tightened the earlier expectation bound at their respective parent mesh. All 224 matched entries tightened the previous seven-order ratios, before and after component clipping. All 64 matched comparisons tightened both the moment and combined probability ceilings, and the finer spatial pass reduced each of its 32 matched combined ceilings. For both models the best results used 2,112 vertices, eight subdivisions per coordinate, 128 radial strips and a 0.25 normal-score spacing. In 12 of 64 comparisons at least one component's optimized moment bound improved its tangent by more than $10^{-10}$ in log probability. None of those improvements occurred in the finest combination.

The [score diagnostics](comparison.csv) retain 38 comparisons with one or more components lacking a positive numerical secant, up to 4,032 of the 225,792 labels. Their aggregate contribution to a tangent ceiling was at most $\exp(-525.57)$ in each affected comparison. Those secants contribute zero to the lower bracket on the implicit ceiling. At Earth's volume under tapering, even the finest score grid leaves a ratio of about 1.253 between the two ends of the implicit bracket. Its upper end still falls well below the normalized occurrence floor. No result depends on treating an unresolved secant as a zero event probability.

## How the calculation changed

The [registered experiment](design.md) uses the same two candidate transports and historical point observations as the earlier [rearrangement](../enco-rearrangement/README.md). Every calculation keeps **all 225,792 labels** with the corresponding raw point likelihoods. It addresses continuous whole-disk model volume, with no fitted packet or eruption estimate updated.

Holding one label fixed, interpolate the vector of coefficient weights bilinearly in radius and bearing. Each geographic point has a deterministic interpolation error vector. Add that same error to all four vertices before applying convexity. For each vertex combine signed coordinate error intervals from all adjacent cells. Bound both the Gaussian mean and variance there. The coefficient covariance is a positive contraction because it results from conditioning standard Gaussian coefficients. Transport contributes a separately integrated positive weight to each vertex. This avoids assigning the maximum transport across a broad cell to its entire area.

The two parent meshes have 512 and 2,048 cells and 544 and 2,112 labelled vertices. Each pass splits each parent into either 16 or 64 transport cells. The fine-cell transport maximum multiplies the exact area integral of the vertex's bilinear weight. The interpolation remainder uses respectively 64 and 128 radial strips and a trigonometric second-derivative bound. Finer subdivisions cannot enlarge the exact geometric mass ceiling or enlarge the signed interpolation-error set. The centres of the enclosing boxes can move, so a derived bound on a Gaussian functional need not improve in every trial.

Within each parent and shape, subcell log masses smaller than the largest by over 700 are raised to that largest value minus 700. This can only increase the bound. The corresponding [Gaussian aggregation](../enco-rearrangement/design.md) keeps separate allowances for upper and lower calculations. The largest difference between the log mass assigned to the vertices and the independently summed cell mass was below $3.64\times10^{-12}$. The largest upward discrepancy in the transport ceiling on nested subcells was below $9.10\times10^{-12}$ in log units. Both are below the registered $10^{-8}$ tolerance.

The [production basis](../../../src/empirical_isopach/models/wrapped_angular/geometry.py) clips the angular taper to zero at a projected radius of $2\times6371.007180918$ km. The [WGS84 integration radius](../../../src/empirical_isopach/core/earth.py) exceeds that constant by about $9.5\times10^{-10}$ km. The physical integration extends through the tiny remaining cap with the model taper clipped there. The radial strips bound values directly, without differentiating through that clipping point.

The [expectation](expectations.csv) and [seven-order](orders.csv) tables include all registered passes. The [probabilities](comparison.csv) preserve both normal-score spacings. Within a label, fixed probability $q$ bounds the expected volume contributed by any event of probability $q$ using the integral of the pointwise top-$q$ means. For an exceedance event of positive probability the resulting contribution must strictly exceed $qT$. This yields an implicit probability ceiling. Secants bracket that **ceiling** from below. They give no lower bound on an exceedance probability. Tangents give probability uppers, combined with the best of the moment bounds in each label before mixing. Earlier [sector floors](../enco-moments/lower.csv) supply all lower probabilities. The [decisions](decisions.csv) and [directed comparisons](ordering.csv) use the strongest available lower and upper probabilities, retaining all unresolved cases.

## Positive controls and area discrepancy

The [manufactured functions](synthetic.csv) include deterministic, singular and nonsingular Gaussian coefficients. The [geometry tests](geometry.csv) use all four scales, both angular powers, zero and positive local support, both parent meshes and both radial strip counts. The [transport checks](transport.csv) use all 882 shapes at each scale in both proposed modes. The [shared-amplitude kernels](isotropic.csv) allow direct comparisons with exact volume distributions and independently summed fine cells.

In the [reduced wrapped comparison](reduced.csv), the coarser positive quadrature with six radial nodes and 16 bearings per panel lost about 641.01 km² in its estimate of Earth's area, or $1.257\times10^{-6}$ of the total. This passed its $5\times10^{-6}$ area tolerance and exceeded the $10^{-8}$ comparison threshold used in log units. The finer ten-node, 32-bearing calculation agreed with the exact area to within $3.7\times10^{-14}$ relative. The discrepancy is specific to the auxiliary positive quadrature. The main calculation integrates the area weights analytically.

To locate the difference, write $u=\log(1+r/8)$. The disk Jacobian after bearing integration is $h(u)=2\pi\,8^2(e^{2u}-e^u)$. On a transformed radial panel $[a,b]$ the $n$-node Gauss–Legendre area error is

$$
\frac{(b-a)^{2n+1}(n!)^4}{(2n+1)((2n)!)^3}\ h^{(2n)}(\xi),\quad \xi\in(a,b).
$$

The indicated derivative is positive and increasing. Endpoint evaluations therefore bracket this error in exact arithmetic. The [panel audit](areas.csv) allows another $10^{-13}$ of the full area for floating-point summation. Repeating the coarse rule on [split radial panels](split.csv) reduced the relative deficit to $8.43\times10^{-10}$ or less. The derivative-based upper was below $5.10\times10^{-9}$. No tested component moment exceeded its vertex bound beyond tolerance in either the original or supplementary control. The positive quadrature checks do not certify arbitrary fields or the software's rounding.

## Reproduction

Restore the [historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence) and set single-thread numerical libraries. From the repository root run

~~~sh
python -m benchmarks.wrapped_angular.enco_interpolation_check --output "$out/interpolation-controls"
python -m benchmarks.wrapped_angular.enco_interpolation_study \
  --root "$old" --output "$out/interpolation"
python -m benchmarks.wrapped_angular.enco_interpolation_plot \
  --input "$out/interpolation" --output "$out/interpolation/limits.png"
python -m pytest -q tests/test_enco_interpolation.py tests/test_enco_interpolation_study.py
~~~

The control command includes the panel-area and split supplements. The main command accepts `--resume` with the same source and input fingerprints. The earlier [rearrangement implementation](../../../benchmarks/wrapped_angular/enco_rearrangement.py) now exposes its Gaussian aggregation as a function so it can operate on either set of spatial weights. To check equivalence on 7,056 components for each transport, use a separate directory for the old source and run the same replay script twice.

~~~sh
prior=$(mktemp -d)
git archive 2870a357e7b2160592ca68576e377b6659258d74 \
  benchmarks/__init__.py benchmarks/wrapped_angular src/__init__.py src/empirical_isopach \
  ':(exclude)src/empirical_isopach/assets' | tar -x -C "$prior"
PYTHONPATH="$prior:$prior/src" python -u benchmarks/wrapped_angular/enco_interpolation_replay.py \
  --output "$out/interpolation-replay" --original
PYTHONPATH=.:src python -u benchmarks/wrapped_angular/enco_interpolation_replay.py \
  --output "$out/interpolation-replay"
~~~

All 12 output keys agreed exactly for each transport. The replay checks the source locations of imported model and benchmark modules. The archived calculation also produced byte-identical arrays with the terrain assets included. The archived and current calculations took about 7.55 and 7.65 CPU seconds respectively. The independent and supplementary controls took 36.81 and 14.38 CPU seconds. These are approximate single-thread costs measured on the shared research host.

The eight complete trials together took 941.77 CPU seconds including process startup and table generation. The [comparison table](comparison.csv) preserves the separate tangent, secant, moment and combined bounds. Arithmetic uses ordinary binary floating point. Outward rounding of the displayed values protects the decimal presentation only.
