# Impossible volumes survive continuous spatial integration

[Retained posterior](retained.csv) · [Unscreened posterior](full.csv) · [Sector calculation](../../../benchmarks/wrapped_angular/sector_probability.py) · [Experiment](../../../benchmarks/wrapped_angular/sector_experiment.py) · [Tests](../../../tests/test_sector_probability.py)

The [earlier check](../enco-tail/README.md) found extreme volumes at discrete quadrature locations. A narrow peak sampled at a single point might occupy much less area than its numerical weight. This calculation instead bounds the probability that a **finite patch** alone contains more bulk fallout than the volume of a sphere with Earth's surface area, approximately $1.083\times10^{12}$ km³.

**For Enco the probability is at least 0.241% under the archived model. For Vesuvius Pollena it is at least 1.39 per million.** Both failures persist after conditioning every component before weight screening. The numbers are model diagnostics. The model has no geological mass budget that would permit such deposits. A small lower bound cannot rule out a large probability.

## Results

Each entry below is a lower bound on the probability of exceeding the column's volume in km³, rounded down. The experiments are retrospective. Enco and Pollena were selected because of the earlier findings. The three thresholds are stress tests, with no claim that a common physical limit applies to all eruptions.

| Survey and model | Mixture | 10,000 | 1,000,000 | Earth volume |
|---|---|---:|---:|---:|
| Enco, archived | 31,715 retained | 0.01878 | 0.01360 | 0.002413 |
| Enco, archived | 225,792 full | 0.01878 | 0.01360 | 0.002413 |
| Enco, planar normalization | 225,792 full | 0.000670 | 0.0000305 | $8.52\times10^{-12}$ |
| Enco, tapered advection | 225,792 full | 0.0000139 | $7.92\times10^{-8}$ | $3.56\times10^{-20}$ |
| Pollena, archived | 9,118 retained | 0.000144 | 0.0000284 | $1.39\times10^{-6}$ |
| Pollena, archived | 225,792 full | 0.000144 | 0.0000284 | $1.39\times10^{-6}$ |

For the two original full mixtures, sectors from 400 to 1,000 km with 9° half-width supply 93% and 97% of the respective Earth-volume bounds. The largest individual terms have a 192 km core, 300 km reach and eccentricity 0.98. These core and reach parameters characterize the model. They are not measured plume extents. Each component uses its own bearing. See the [retained](retained-contributions.csv) and [full](full-contributions.csv) decompositions.

The [29-case table](retained.csv) includes every archived survey. The next largest Earth-volume floor is $2.44\times10^{-12}$ at Pirehueico. At one million km³ the floors at Pirehueico and Bunmei are much larger, at least $9.30\times10^{-5}$ and $4.24\times10^{-5}$. In those two cases the calculation conditions on the archived approximation to the bounded observations. See [joint event bounds](../enco-censored/README.md) for a separate analysis before approximating those observations.

Changes in lower bounds alone cannot put models in order. The [two candidate transports](../transport-normalization/design.md) still permit unbounded Gaussian field corrections. A subsequent [whole-disk calculation](../enco-envelope/README.md) bounds the Enco exceedance probability above as well. Both revisions reduce this risk compared with the original model. Their bounds overlap each other.

## Why a sector bounds a continuous volume

In the equal-area chart the rescaling by the two reciprocal axis factors has determinant one. Use chart radii in km and thickness in cm. A sector with half-width $\delta$ radians and radii $r_0,r_1$ has area $A=\delta(r_1^2-r_0^2)$. In a single component let $M$ be the deterministic log transport, $B$ the row of basis functions and $\beta\sim N(b,C)$ the **shared** vector of regional coefficients. Bars denote area averages over the sector. Jensen's inequality and positivity outside the sector imply

$$
\log V \ge \log(10^{-5}A) + \overline M + \overline B\beta.
$$

The factor converts cm to km. The right side has a scalar Gaussian law. It uses neither independent site draws nor any sampling of the preserved-bed scatter. A coherent field shares its coefficients across the whole patch. The result would be invalid if a different mixture component were chosen at each position.

### Enclosing the two averages

Use 24 candidate sectors per component, combining six radial ranges in km (50–200, 100–500, 250–800, 400–1,000, 600–1,200, 700–1,450) with four angular half-widths (2°, 5°, 9°, 15°). Drop any that intersect the inner continuation disk. This leaves 20 sectors at Aso-4 and all 24 at the other 28 surveys. The centre bearing equals the shape label's bearing, including its assigned reference bearing in the isotropic case. This fixed menu gives valid lower bounds even where other choices would improve them.

* Average each harmonic of order $j$ analytically by multiplying its value on the sector's central bearing by $\sin(j\delta)/(j\delta)$, with limit one. Split radius into equal steps and give a step $[a,d]$ weight $(d^2-a^2)/(r_1^2-r_0^2)$.
* Bound the radial factors separately before multiplying. For instance, $r/\sqrt{r^2+s^2}$ increases and the antipodal taper decreases. Bound their product using opposite endpoints. Use the same rule for the variance normalization and the local directional corrections, keeping sine and cosine signs in the box. This yields $\overline B=c+u$, $|u_j|\le e_j$.
* Bound the deterministic log transport from below. Use the angular mean of the along-wind cosine and endpoint bounds for the positive radial factors. The two extra dilution labels require a lower bound on $-3\overline{\log(1+X)}$. Concavity gives $-3\log(1+\overline X)$, in which an upper bound on the average stretch suffices. Bound the opposing spread by taking angular variance one and the greatest possible deflection at the sector edge. This deliberately discards information. The result is $M_0\le\overline M$. The full expression follows the [transport implementation](../../../src/empirical_isopach/models/wrapped_angular/geometry.py).

### Turning the enclosure into a probability

The mean of the Gaussian margin above $\log v$ is at least

$$
m_*=\log(10^{-5}A/v)+M_0+cb-e|b|.
$$

The standard deviation differs from $\sigma_0=\sqrt{cCc^\top}$ by at most $\|e\|_2\sqrt{\|C\|_\infty}$ by the triangle inequality for the covariance seminorm. The matrix norm is the maximum absolute row sum. For $m_*\le0$ use the lower permitted standard deviation in $\Phi(m_*/\sigma)$. For $m_*>0$ use the upper one. At zero deviation use the deterministic indicator of strict exceedance. In particular a zero margin and a possible zero deviation give a lower probability of zero. Keep the **maximum** valid lower bound across sectors within each component. Adding overlapping probabilities would overcount outcomes. Finally average over the mixture weights. This is a bound on the volume of the full surface even though only one sector per component is used.

## Checks and limits

For the retained mixtures run 128 and 1,024 radial subdivisions, with 4,096 additionally for Enco and Pollena. Enco's planet-volume floor rises from 0.001522 to 0.002312 to 0.002413. All three are usable bounds regardless of convergence. Use 4,096 for each unscreened calculation. Every archived covariance was symmetric and the smallest eigenvalue exceeded $2.25\times10^{-5}$. The tests check against separate radial and angular Gauss–Legendre integration of the production geometry, including different bearings, local support and antipodal taper. Radial division encloses the true average in real arithmetic. The computation uses double precision, with small numerical allowances and rounded CSV output. It is not a directed-rounding certificate. Extremely small probabilities can underflow to zero.

Unscreened Gaussian conditioning is applicable to these two surveys because all fitting rows are points under the [minimum policy](../../../docs/methods/reported-minimum-fitting.md). Very small component weights can underflow. Since each probability is at most one, the omitted probability is at most the underflowed mass, unlike a calculation of an unbounded expectation. Reproducing a physically implausible result under this conditioning implicates the model even if the published numerical checks succeed.

## Reproduce

Restore the [frozen inputs and environment](../enco-tail/reproduce.md#restore-the-frozen-evidence), then run the following from the project root.

~~~sh
python -m pytest -q tests/test_sector_probability.py
python -m benchmarks.wrapped_angular.sector_experiment retained --root "$old" --output "$out/continuous"
python -m benchmarks.wrapped_angular.sector_experiment full --root "$old" --output "$out/continuous"
~~~

The replay checks the list of surveys and the input, posterior and integral digests before calculation. The two contribution tables assign a winning sector to each component and threshold with a positive computed term. A contribution is a share of the computed lower bound. It cannot be interpreted as the spatial probability that a particular geographic region receives fallout.
