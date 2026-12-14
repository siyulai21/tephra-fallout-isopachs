# How much do the revised means change expected volume?

[Study design and proof](design.md) · [Complete-disk bounds](ceilings.csv) · [Contributions by radius](annuli.csv) · [Calculation](../../../benchmarks/wrapped_angular/enco_envelope.py)

**Both proposed transport laws lower the expected whole-deposit integral at Enco and Pirehueico.** The comparison holds before any removal of small-weight components or sampling of interval readings. At Enco, both changes also lower the probability that one continuous draw exceeds the volume of the Earth-area sphere. These are changes in model behaviour on development cases. None of the bounds supplies a geological volume estimate.

## Expectations

The table shows lower bounds under the original transport law and upper bounds under the revised laws, all in km³. Lower values are rounded down and upper values up. Each revised calculation covers the entire Earth at both resolutions.

| Survey | Original lower | Planar normalization, 512 cells | Planar normalization, 2,048 cells | Tapered advection, 512 cells | Tapered advection, 2,048 cells |
|---|---:|---:|---:|---:|---:|
| Enco | $8.45\times10^{43}$ | 129,269 | 14,989 | 30,333 | 62.724 |
| Pirehueico | 268,820 | 97,185 | 2,031 | 85,642 | 80.609 |

The original Enco floor comes from the [disjoint radial bands](../enco-censored/bounded-surveys.csv). The stronger original Pirehueico floor comes from the [joint three-interval calculation](../enco-tilt/pirehueico.md). Even the earlier, independently specified Pirehueico floor of 51,318 km³ exceeds both fine ceilings. Comparing the two ceilings to each other cannot establish which revision gives the smaller expectation.

The original [global norm ceilings](../enco-censored/README.md) at Pirehueico were about $4.79\times10^{16}$ and $4.78\times10^{15}$ km³. A single constant over all directions and all radial scales was much too conservative. Retaining the covariance after all readings, the finite intervals, and the geographic variation in log thickness makes the comparison possible.

## Extremely large draws at Enco

Take $T=4\pi R^3/3$, where $R$ is the radius of a sphere with the surface area of the WGS84 ellipsoid. Here $T$ is approximately $1.08321\times10^{12}$ km³. For nonnegative volume $V$, Markov's inequality gives $\Pr(V>T)\le E[V]/T$. The [continuous-sector calculation](../continuous-volume/full.csv) gives independent lower bounds for the same full prior and observations.

| Enco transport | Lower probability | Upper probability from the fine disk |
|---|---:|---:|
| Original | $2.4137\times10^{-3}$ | — |
| Planar normalization | $8.5278\times10^{-12}$ | $1.3837\times10^{-8}$ |
| Tapered advection | $3.5636\times10^{-20}$ | $5.7906\times10^{-11}$ |

The original lower probability exceeds both revised upper probabilities. The revised intervals overlap. A comparison at such an extreme threshold says little about tail probabilities at tens or hundreds of km³.

## What was checked

- The input hashes, station order, vent and number of prior components match the [first censored-survey study](../enco-censored/design.md). The calculation keeps all 225,792 shape and covariance combinations, including combinations whose ordinary floating point likelihood underflows. It uses the same treatment of a reported minimum as a point in each survey.
- Both partitions cover 510,065,622 km² to the nearest km². The first uses 16 radial intervals and 32 bearings. Bisection of every radius and angle gives 32 intervals and 64 bearings. The continuation boundaries at 5.9564 km for Enco and 10.6444 km for Pirehueico are explicit radial edges. The unsampled core and antipodal rim both enter the sum.
- In each cell the calculation bounds the physical kernel and basis **pointwise**, then uses the conditional Gaussian moment, interval event bounds and exact cell area. A complete partition already gives an upper bound. Subdivision tightens the inequality. The two values need not be close. Every coarse annulus gave a smaller sum after subdivision. For example, at Enco the tapered model’s coarse annulus from 6,144 to 12,288 km alone contributed about 29,983 km³ to the ceiling. That large allowance reflects loose bounds over a very broad radial range.
- At Enco the earlier [full-mixture numerical estimates](../enco-tail/enco-exchange.csv) using the finer of two quadrature grids were 2,094.94 and 12.545 km³. Both lie below the new ceilings. They are numerical cross-checks and play no role in the inequalities.
- [Independent tests](../../../tests/test_enco_envelope.py) check angular extrema, negative and positive bearings, the inner continuation, optional local support, all three dilution rules, the disk rim, a correlated three-interval Gaussian integral and direct Earth integrals for reduced priors with and without a bounded observation. The cases with a bounded observation include an exact and an interval reading at the same coordinate.
- The inequalities hold in real arithmetic. Small additive allowances in the implementation protect the trigonometric, basis and log-transport bounds against rounding. Linear algebra and log sums use ordinary double precision. The tests provide numerical evidence without formally certifying every operation.

## Reproduce

Restore the [fixed archive and single-thread environment](../enco-tail/reproduce.md#restore-the-frozen-evidence) from a checkout containing the study code. Run from the repository root.

~~~sh
python -m pytest -q tests/test_enco_envelope.py
python -m benchmarks.wrapped_angular.enco_envelope --root "$old" --output "$out/envelope"
~~~

The two resolutions together used about 147 CPU seconds on the development machine. This calculation uses no simulated draws. The archived posterior is used to verify packet identity and recover the Earth geometry. The integral itself starts from the original observations and the complete discrete prior.
