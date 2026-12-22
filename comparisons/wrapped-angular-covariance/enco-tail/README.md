# Why Enco's upper volume limit failed

[Derivations and assumptions](methods.md) · [Reproduction](reproduce.md) · [Catalogue diagnostics](posterior-tails.csv) · [Transport comparison plan](../transport-normalization/design.md)

Independent extensions cover [continuous spatial volume](../continuous-volume/README.md), [bounded observations](../enco-censored/README.md), [precision of volume quantiles](../calibration/monte-carlo/README.md) and [map quantile inversion](../enco-quantiles/README.md).

**The archived Enco model assigns appreciable probability to physically impossible deposits.** Of 131,072 simulated fields, 431 exceed the volume of a sphere with Earth's surface area. A calculation independent of those draws gives a lower probability bound of 0.3249% on the finer archived grid. Sampling and integration explain the two numerical warnings. Increasing the computational budget alone leaves the physical failure intact.

This retrospective analysis uses the [29-case revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/eruptions). The estimates below describe that archive and paired experiments. They do not replace the [Enco case record](../../../eruptions/mocho-enco/README.md). The historical recipe fits the one reported minimum at its stated value, alongside 41 measurements. These locations span 5.96–23.35 km in the equal-area chart.

![Enco shows a large extreme tail. At Pollena the simulated draws end well before the model probability of exceedance becomes negligible.](survival.png)

[Plotted values](survival.csv) · The shaded bounds apply to the model on the 20 × 144 grid. A finite sample fraction can leave this band. Each dot marks the fraction immediately below the largest draw.

## Separate three effects

1. **Spatial resolution.** Replaying every draw matched the archived integrals within $2.4\times10^{-15}$ relative error. Twelve fields changed by at least 1% between the archived grids. Among the 32 fields changing by at least 0.5%, a higher radial order cut the maximum discrepancy against a 28 × 192 comparison grid from 1.84% to 0.0314%. Doubling bearings and changing angular phase alone left 1.82%. Across all draws, the upper limit changed only from 3,095.02 to 3,094.98 km³ when switching archived grids. [Replay and crossed checks](legacy-replay.json)
2. **Sampling variability.** The archived 26.2% shift in the upper limit was between successive draw counts. An independent, weighted calculation at 524,288 draws put the 97.5th percentile at 2,997 km³. The conservative 95% simultaneous Monte Carlo range of 2,829–3,214 km³ includes the archive's last value. Across both new budgets, every one of 655,360 fields changed by less than 0.017% between the 20 × 144 and 28 × 192 grids. [Replicates](replicates.csv) · [Pooled estimates](stratified.json)
3. **Distal extrapolation.** Above that independent 97.5th percentile, 74.46% of the posterior weight comes from the 192 km core and 25.43% from the 48 km core. The weighted median fraction of each such deposit's volume beyond 300 km is 98.27%. The original advective exponent can grow by more than 250 natural log units along the transport axis before dilution. A broad core can fit the nearby observations while predicting overwhelming growth well beyond them. [Contributions by shape family](enco-families.csv)

The shapes driving probability and expectation differ. Among the retained components, a 192 km core, 300 km reach and eccentricity 0.98 carry 1.29% of the posterior weight and contribute 97.5% of the lower probability bound at the Earth-sized reference sphere. With the same core but 30 km reach and eccentricity 0.90, a family with only 0.0081% of the weight contributes 99.87% of the expected integral.

## Can the largest simulations explain the upper limit?

**Even replacing every simulated volume above 10,000 km³ with the smallest value in the sample leaves the 97.5th percentile at 267.45 km³.** Simply capping the 431 largest values at the volume of Earth would leave the percentile unchanged. The remaining simulations already put substantial weight on very large deposits.

This retrospective check of 16 December 2026 keeps all 131,072 [archived draws](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/earth-integrals.json) at equal weight. The 100 and 10,000 km³ thresholds come from the [earlier probability analysis](../enco-projection/README.md). They test the model’s behavior. Neither is a proposed geological limit. Each row is a separate calculation with the same sample size.

| Values allowed to change | Count | Smallest attainable 97.5th percentile (km³, rounded) |
|---|---:|---:|
| None | 0 | 3,094.981 |
| Above the volume of a sphere with Earth’s surface area | 431 | 1,774.512 |
| Above 10,000 km³ | 2,685 | 267.449 |
| Largest 4,215 | 4,215 | 100.018 |
| Largest 4,216 | 4,216 | 99.998 |

**Why these are sharp limits.** Order the original values from smallest to largest, starting at index zero. Changing $m$ values can move at most $m$ additional entries below any given value. The new entry at index $i$ is therefore at least the original entry at $i-m$ when $i\ge m$. The [archived calculation](../../../src/empirical_isopach/models/wrapped_angular/integrate.py) interpolates linearly at index $0.975(131072-1)=127794.225$. Move both neighboring indices down by $m$ and use the same interpolation fraction. Replacing the largest $m$ entries by the original minimum attains both bounds at once.

In all, 7,493 draws exceed 100 km³. It takes **at least 4,216 replacements** to bring this percentile down to 100 km³ or less. The last step depends on the interpolation rule. Applying the 10,000 km³ test separately to the two equally sized populations gives minima of 260.45 and 279.18 km³. The [continuous model calculation](../enco-projection/README.md) separately places more than 2.8527% of probability between 100 (exclusive) and 10,000 km³ (inclusive). Moving only mass above that band cannot erase the mass inside it. The finite ranks describe these draws alone. A change in prior, weighting or sites requires a new comparison.

**Could a different grid remove the numerical warning?** At each draw budget let $e$ be the maximum of $|V_\mathrm{coarse}/V_\mathrm{fine}-1|$ across paired fields. Monotonicity bounds the coarse percentile between $1-e$ and $1+e$ times the fine percentile, even if ranks change. The two final calculations used 32,768 and 131,072 draws respectively. Taking the highest possible earlier value and the lowest possible later one still forces an increase of at least **21.53%**, above the 12% tolerance. This checks the two archived rules only.

The [replay](../../../tests/test_enco_tail.py) checks the [archived integration file’s digest](stratified.json), compares the shifted ranks with explicit substitutions in memory and checks both budgets. After seeing the first result we checked the ranks with decimal arithmetic and searched over replacement counts. Both checks agreed at the displayed precision. The archived integration file at [the starting revision](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d55080f3a6fef91a60cb5b21b7d640970f33e47d/eruptions/mocho-enco/results/wrapped-angular-covariance/earth-integrals.json) matches the earlier study byte for byte. No simulation or refit is needed.

~~~sh
python -m pytest -q tests/test_enco_tail.py -k upper_rank
~~~

## How far does the problem extend?

The [full catalogue](posterior-tails.csv) records all 29 fitted mixtures and the two grids. These selected cases illustrate why finite draw maxima alone are insufficient. All volumes are bulk km³. Each expectation here conditions on the retained Gaussian mixture and uses the finer archived grid. Integration of the pointwise median, the median of whole-field integrals and the expected integral are distinct.

| Archived case | 97.5th percentile of draws | Largest draw | Expected integral | Draws exceeding one million km³ |
|---|---:|---:|---:|---:|
| Enco | 3,095 | 9.34 × 10¹⁸ | 1.91 × 10¹⁴ | 1,839 / 131,072 |
| Vesuvius–Pollena | 10.84 | 240,625 | 8.47 × 10⁷ | 0 / 32,768 |
| Pirehueico | 141.78 | 576,915 | 3,314 | 0 / 8,192 |
| Sakurajima Bunmei | 10.74 | 3.86 × 10⁶ | 1,164 | 3 / 32,768 |

Pollena passed the archived integration and draw checks. Even so, its model assigns at least $1.97\times10^{-6}$ probability on the finer grid to a volume exceeding the Earth-sized reference sphere. Small lower bounds elsewhere are inconclusive. The expectation is a stress diagnostic dominated by rare fields. It should not be used as an estimate of erupted volume.

## Rare components and the cost of screening

The [direct calculation](enco-screen.csv) reconstructs the weights of all 225,792 components in the Enco model. Retaining 31,715 components discards 0.00507% of posterior mass, enough to change a CDF anywhere by at most 0.000051. The extreme tail already appears among retained components. Restoring the others makes the expected integral vastly larger. The two full-mixture grid calculations differ by about 30% relative to the coarser value. Neither resolves that expectation precisely.

A [mesh-independent check](wedge.json) uses only a 1° wedge at radii 800–900 km along each component's own bearing. Those regions alone imply an expectation of at least $2.35\times10^{43}$ km³ before screening, up to floating point rounding. One discarded component has posterior weight about $2.07\times10^{-68}$ yet contributes at least $1.49\times10^{43}$ km³. Repeating the [wedge calculation on seven point-likelihood surveys](point-wedges.csv) also gives a floor of 200 km³ for Pollena. The same wedge need not capture an important part of every deposit.

## Two experimental changes to transport

Both alternatives retain the training observations, residual covariance, shape grid, angular dilution and integration domain. The numbers below use the larger independent draw budget. Ranges quantify simulation error for a fixed posterior and 28 × 192 grid. They exclude input, model and discretization uncertainty.

| Enco model | 2.5th percentile | Median integral | 97.5th percentile | Monte Carlo range for 97.5th | Expected integral before screening, 20 × 144 |
|---|---:|---:|---:|---:|---:|
| [Archive](stratified.json) | 0.524 | 1.807 | 2,997 | 2,829–3,214 | Unresolved, above 10⁴³ on both grids |
| [Planar normalization](normalized-transport/stratified.json) | 0.520 | 1.718 | 69.08 | 64.75–74.08 | 2,095 |
| [Tapered advection](tapered-advection/stratified.json) | 0.515 | 1.642 | 24.40 | 23.08–25.74 | 12.55 |

[Normalization replicates](normalized-transport/replicates.csv) · [Taper replicates](tapered-advection/replicates.csv)

The archived workflow sampled 131,072 fields for the original model and stopped at 8,192 and 32,768 for the alternatives. Applying the same statistical bound to those runs, allowing for the five possible stopping budgets, gives separate 95% Monte Carlo ranges for the upper percentile of 2,316–4,161, 47.25–127.57 and 22.83–29.47 km³. All three independent quantile estimates for each model lie within the corresponding ranges calculated for the workflow draws. The median share beyond 300 km among the most voluminous 2.5% of fields falls from 98.27% to 42.16% and 43.99% respectively.

The archive's integral of the pointwise median is 1.069 km³. The corresponding experiments give 1.046 and 1.020 km³. The upper tails are far more sensitive to the transport assumption. On the 20 × 144 grid before screening, the probability of a volume above one million km³ is at least $4.83\times10^{-5}$ with planar normalization and at most $1.26\times10^{-5}$ with tapered advection. The difference persists on the coarser grid.

**Why the likelihood matters.** The [point-data identity](methods.md#what-planar-normalization-changes-after-fitting) shows how the fitted intercept can offset the imposed amplitude reduction. Holding all normalized conditional laws fixed, the [mesh-independent bounds](normalization.json) prove that substituting their own posterior weights for the archived weights cuts expectation by more than $10^{19}$ before screening. This is a diagnostic exchange of component weights. It isolates a mechanism and cannot supply a geological volume.

[Crossing all three fits](enco-exchange.csv) separates the change in the shape probabilities from changes in each shape's predicted field. The entries are expected integrals in km³ using all 225,792 components on the 20 × 144 grid. Rows specify the conditional fields and columns their weights. Only the diagonal combinations correspond to actual fitted models. Magnitudes above $10^{40}$ are rounded to orders of magnitude because large changes persist between the grids.

| Conditional fields | Archived weights | Normalized weights | Tapered weights |
|---|---:|---:|---:|
| Archived | $\sim10^{61}$ | 2,091 | $\sim10^{116}$ |
| Normalized | $\sim10^{62}$ | 2,095 | $\sim10^{117}$ |
| Tapered | 39.79 | 28.10 | 12.55 |

Using normalized weights makes the two rows with a common spatial gradient agree to within 0.21% on each grid. Tapered fields suppress the most extreme integrals even with archived weights. In the reverse exchange, assigning the tapered weights to the archived fields increases the expectation by many orders of magnitude. Weight changes can move either way when combined with unlike fields. These calculations diagnose sensitivity to the fitted model and exclude geological interpretation of the exchanged combinations.

Planar normalization rescales each transport mean while retaining spatial gradients. Tapering reduces the near-vent slope and suppresses off-vent maxima in the transport mean. Both still allow unbounded Gaussian residuals. Model choice also requires held-out prediction, known-volume tests, contour geometry and the scientific consequences of changing proximal slopes. This study uses the archive that revealed the problem, which limits its value as independent validation.
