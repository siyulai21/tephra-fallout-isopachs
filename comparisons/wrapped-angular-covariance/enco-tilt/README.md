# What a variance-preserving calculation reveals about expected volume

[Fixed design](design.md) · [Survey and component summaries](bounds.csv) · [Disjoint radial bands](bands.csv) · [Pirehueico decomposition](pirehueico.md) · [Program](../../../benchmarks/wrapped_angular/enco_tilt.py)

**At Enco and Pirehueico, the original model has the largest expected volume, followed by planar normalization and then tapered advection.** At Enco, planar normalization has expectation at least 1,410 km³. Tapered advection has expectation at most 62.724 km³. The lower bound for the original law exceeds $2.04\times10^{61}$ km³. This extreme value is evidence of extrapolation failure in a model with unbounded log thickness. It supplies no plausible estimate of the eruption’s extent or size. The Pirehueico comparison needs an extra step combining two completed calculations.

A mean can be driven by a very small probability of enormous values. The [separate probability calculation](../enco-moments/README.md) checks exceedance at fixed thresholds. Neither a low nor a high expectation identifies the 97.5th percentile of whole-field volume.

## Ten historical surveys

Each entry is a **lower bound** in km³ on the posterior expectation of the entire continuous field. The bounds use all 225,792 components and the joint likelihood of the accepted rows. No second application of the screening threshold or sampling of latent bounds enters. The first eight surveys contain upper or interval reports. Enco and Pollena are point-likelihood controls under the [reported-minimum convention](../../../docs/methods/reported-minimum-fitting.md).

| Historical survey | Earlier 0.5° | Revised calculation at 0.5° | Best 256 | Best 512 | Normalized 256 | Tapered 256 |
|---|---:|---:|---:|---:|---:|---:|
| Pirehueico | 15.67 | 5,352 | 51,310 | 52,150 | 26.98 | 0.6905 |
| Sakurajima Bunmei | 0.001161 | 29.62 | 296.1 | 300.8 | 0.9255 | 0.01585 |
| Hudson | 0.001046 | 0.3268 | 7.140 | 7.149 | 6.659 | 5.976 |
| Askja | $2.036\times10^{-13}$ | 0.003469 | 0.05927 | 0.05963 | 0.05952 | 0.05903 |
| Sakurajima Satsuma | $1.910\times10^{-5}$ | 0.01348 | 0.3719 | 0.3724 | 0.3596 | 0.3394 |
| Huilo | 0.3326 | 2,024 | 14,910 | 15,340 | 0.08839 | 0.07540 |
| Neltume | $7.651\times10^{-4}$ | 0.3703 | 3.314 | 3.365 | 0.1440 | 0.1183 |
| Sakurajima An-ei | $1.006\times10^{-6}$ | 0.005050 | 0.08295 | 0.08327 | 0.04127 | 0.02541 |
| Enco | $8.454\times10^{43}$ | $5.667\times10^{60}$ | $1.746\times10^{61}$ | $2.048\times10^{61}$ | 1,410 | 2.414 |
| Pollena | 1,408 | $5.900\times10^{6}$ | $5.707\times10^{7}$ | $5.801\times10^{7}$ | 8.203 | 0.2073 |

The first four columns after the survey use the original transport. The [earlier calculation](../enco-censored/README.md) and the fixed-width control use the same 0.5° half-angle. Each “best” calculation takes the strongest of five allowable half-angles for each component and 50 km radial band, then adds only disjoint radial bands. The resolution numbers are subdivisions **within each radial band** for the sector mean enclosures. The two candidate columns use the same angular alternatives at 256 subdivisions. The displayed bounds are rounded down. The [full table](bounds.csv) retains additional digits, the fixed-angle candidate controls and the norm-based comparison.

At Pirehueico, simply retaining the Gaussian variance, averaging the log field by area and shifting the event integral raises the bound from 15.67 to over 5,352 km³ at the original angle. Varying the angle raises it further to over 51,318 km³. At Sakurajima Bunmei the corresponding sequence reaches over 296 km³. The original Pollena and Enco controls have no event readings. Their improvements arise from how much of the physical field is retained in the inequality, including its uncertainty.

## Comparing expectations

A larger lower bound alone cannot establish a larger expectation. The [independent disk ceilings](../enco-envelope/README.md) cover both revisions over the whole Earth, including the unsurveyed central region, and use the same complete discrete mixture and observations as the new lower bounds.

| Survey and law | New lower, km³ | Whole-disk upper, km³ |
|---|---:|---:|
| Enco, normalized | 1,410 | 14,989 |
| Enco, tapered | 2.414 | 62.724 |
| Pirehueico, normalized | 26.98 | 2,031 |
| Pirehueico, tapered | 0.6905 | 80.609 |

- At Enco even the fixed 0.5° lower bound for normalization exceeds 113.9 km³, well above the tapered upper bound. Both revised expectations are smaller than the original one.
- At Pirehueico both revised upper bounds lie below the original 256-subdivision floor. A separate [three-interval study](pirehueico.md) reduced the upper allowance for the probability of the observed intervals in the denominator. The original 256-subdivision numerator then gave a floor above 268,820 km³, including at least 175,989 km³ from components omitted by the two screens. The two revised enclosures in the table overlap.
- At the remaining eight surveys the [initial candidate ceilings](../enco-censored/bounded-surveys.csv) leave the ordering open. A [separate Pollena study](../enco-pollena/design.md) tests sharper disk ceilings.

### Post hoc combination at Pirehueico

The lower and upper studies both condition on the same point reports and the same three intervals. They sum over the same 225,792 possibilities under each law. Only after seeing the results did we combine the two event bounds for the revised laws. The calculation transfers an **upper bound on the probability of the interval event**. It does not transfer a volume, a prior or an observation between models.

For one transport law let $P$ be the probability of that event conditional on the point data and let $N$ be the expectation of volume times its indicator, given just the point data. The target is $N/P$. The reported lower $L$ in the [sector table](bounds.csv) has the form $N_-/U_1$, with $N_-\le N$ and $U_1\ge P$. The [disk calculation](../enco-envelope/ceilings.csv) gives a tighter upper $U_2\le U_1$ by combining the earlier bound with a tangent to the joint log density on the three measured intervals. The disk upper bound on volume itself divides by a **lower** event bound. Its separately recorded upper event bound gives the stronger sector result

$$
E[V\mid\text{all readings}]\ \ge\ L\exp(\log U_1-\log U_2).
$$

For planar normalization, $\log U_1=-5.75038761721$ and $\log U_2=-7.39385482245$. The multiplier exceeds 5.173. Thus the original floor of 26.985875 km³ becomes **over 139.59 km³**, above the tapered ceiling of 80.609 km³. For tapered advection the corresponding multiplier exceeds 5.270, raising the 0.6905 km³ floor to more than 3.639 km³. The [replay test](../../../tests/test_enco_tilt_study.py) verifies both disk levels, the original likelihood checks, and this comparison in log and ordinary units. It makes no change to the registered table.

### A discrepancy at Huilo

On the archived Huilo packet, the two [direct Gaussian grid expectations](../enco-tail/posterior-tails.csv) are both about 3.885 km³. The new calculation with all prior components and the original joint likelihood gives at least **15,349 km³** on the continuous disk. The two calculations differ in their component populations, treatment of latent readings and spatial integration. Their discrepancy cannot be assigned to one of those differences here.

One contribution alone illustrates the sensitivity. In the 512-subdivision calculation, group 238 and shape 89 use a 192 km source scale, 100 km reach and eccentricity 0.98. The sector in the projected 800–850 km band has bearing 157.5° and half-angle 5°. Its contribution to the registered floor is 234.17 km³. The separate direct check below gives 245.73 km³ using a Jensen bound and 370.81 km³ by positive quadrature of the inscribed event box. All three use the same upper denominator. The two direct numerical comparisons are checks on the sector calculation. They supply no additional certified floor. These are contributions to a model expectation from one sector and one component. The lower bounds of 0.08839 and 0.07540 km³ for the revised laws cannot by themselves order the expectations.

## How the lower bound works

Within a sector Jensen’s inequality bounds the spatial integral from below by the sector area times the exponential of its area-averaged log thickness. Conditional on exact point reports, that average has a Gaussian random part. Integrating its exponential analytically retains half the Gaussian variance on the log scale. The remaining probability integral for upper and interval readings is evaluated at a shifted Gaussian mean by completing the square. The shifted mean applies only inside this calculation. All reported limits and both endpoints of each interval stay fixed.

A finite box inside each reported event gives a lower bound on the shifted probability, and the original unshifted event gives the upper denominator. Substitution of the true sector basis for the centre of its coordinate box introduces a linear term and a positive semidefinite quadratic remainder. The program drops the latter and bounds the linear term uniformly over the box. The [derivation](design.md#conditional-identity) gives the complete expression. The calculation uses all point and event rows once, with the measured positions and covariance structure of the historical edition. The [coordinate check](../enco-censored/shared-positions.json) is repeated before each survey is analyzed.

## Numerical checks

- All existing survey hashes, training row orders, vent positions and event probability brackets were rechecked. The [component summary](bounds.csv) records the zero-based identifiers of the largest individual contribution, its sector and its log contribution including prior, point likelihood and event denominator. A single contribution is not a component’s entire expectation.
- For every original survey, all three bounds increased when the number of radial subdivisions doubled. The best-angle floor rose by 0.12% at Hudson to 17.30% at Enco. Across all 40 evaluations, varying the half-angle improved the fixed-angle floor by factors from 3.08 to 27.70. The radial bands are a subset of the whole disk. Even exact integration over these sectors would leave a lower bound.
- Computing separate allowances for the individual basis coefficients improved the best-angle floor over a Euclidean norm allowance by 0.030% to 0.429%. The full coordinatewise calculation ran for 623,281,564 of 1,038,643,200 terms. The faster norm allowance was retained for terms whose best possible contribution was negligible. For each covariance group and radial band, their total foregone improvement is no larger than $\exp(-32)$ times the largest computed fixed-angle lower contribution in that group and band. Every term still enters the sum. The implementation does not drop small-weight components.
- Independent [numerical tests](../../../tests/test_enco_tilt.py) compare direct Gaussian integration, point-only limits, rare events, repeated positions, shifted bases and polar area averages in multiple quadrants. The calculations use log-domain sums. The analytic inequalities hold before floating-point rounding. The [Hudson check](../enco-censored/hudson-roundoff.md) illustrates the sensitivity of an extreme Gaussian log probability to the order of operations.
- A [separate calculation](../../../benchmarks/wrapped_angular/enco_tilt_check.py) reconditions the joint covariance of actual readings and area averages by a Schur complement. It uses the shifted center to identify the integration box and directly integrates the original conditional moment on that box. It independently recomputes all 225,792 point likelihoods and evaluates the leading contribution of each of the 40 comparisons. Each direct Jensen term exceeded the corresponding registered term, with a minimum margin of 0.00129 in log units. In 32 of 40 comparisons the event dimension is three or less, permitting a second check by positive product quadrature or direct Gaussian evaluation in dimension zero. [All 80 checks](leading-check.csv) retain both orders, 16 and 32 nodes per dimension. The largest change in log units was below $2.46\times10^{-13}$. These checks test the most influential terms, with no claim of an integration error certificate for the whole Earth.
- The original long calculation began before the [inward rounding guard](../enco-moments/README.md#checks-and-limitations) was added. That guard changes a box only if the old code would have stopped on an escaped endpoint. The nine surveys in that run finished without such an exception. The two alternative Pirehueico models ran with the guard in place.

## Reproduce

Restore the [historical survey files](../enco-tail/reproduce.md#restore-the-frozen-evidence) and single-thread environment. The second command runs the original law at two resolutions and each revised law at one resolution. The third combines receipts without recomputing the field. The last checks the leading contributions by a separate numerical method.

~~~sh
python -m pytest -q tests/test_enco_tilt.py tests/test_enco_tilt_check.py tests/test_enco_tilt_study.py
python -m benchmarks.wrapped_angular.enco_tilt --root "$old" --output "$out/tilt"
python -m benchmarks.wrapped_angular.enco_collect tilt --source "$out/tilt" --output "$out/tilt-tables"
python -m benchmarks.wrapped_angular.enco_tilt_check --root "$old" \
  --bounds "$out/tilt-tables/bounds.csv" --output "$out/tilt-tables/leading-check.csv"
~~~

Use repeated --case and --mode arguments for subsets. The collector accepts several source directories and checks that each expected file occurs once. The historical Pirehueico control ran first, with its timing unrecorded. The other 38 evaluations used approximately 1,431 CPU seconds in total. Assembly and the independent checks used a further 46 CPU seconds.
