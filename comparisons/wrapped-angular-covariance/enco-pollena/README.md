# What changes in the Pollena tail after revising transport?

[Registered design](design.md) · [Expectation comparisons](expectations.csv) · [Exceedance comparisons](probabilities.csv) · [Program](../../../benchmarks/wrapped_angular/enco_pollena.py)

**The original Pollena model has a much larger expected volume than either revision, even after both probability filters.** Under the historical point likelihood, the original law has expected volume at least 1,509,136 km³ in each population. The corresponding initial upper bounds for planar normalization and tapered advection are 97.157 and 10.386 km³. A [separate refinement](#one-additional-subdivision) also orders the two revised expectations before filtering. Such extreme expectations reveal how a model extrapolates beyond the measured field. None of these numbers estimates the size of the AD 472 eruption.

The original survey contains 123 rows. It treats 86 reported minima as point measurements at their stated endpoints under the [historical policy](../../../docs/methods/reported-minimum-fitting.md). It has no interval or upper-limit rows. The event probabilities therefore come from conditioning a Gaussian field on point values. Treating those 86 minima this way is a substantial scientific assumption. The [frozen data](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4), measured locations, vent, covariance and prior are common to all comparisons. Pollena was chosen after seeing its tail failure.

## What the expectation bounds establish

The [full-prior lower calculation](../enco-tilt/README.md) uses disjoint sectors. The [whole-disk upper calculation](../enco-envelope/README.md) permits the largest compatible pointwise Gaussian moment in every cell. The table rounds lower values down and upper values up. Every entry is in km³ under the corresponding complete point posterior, before either filter.

| Transport law | Earlier lower bound | Tilted lower, 256 | Tilted lower, 512 | Upper, 512 cells | Upper, 2,048 cells |
|---|---:|---:|---:|---:|---:|
| Original | 1,408 | 57,075,418 | 58,016,264 | — | — |
| Planar normalization | 0.00193 | 8.203 | — | 24,835 | 97.156 |
| Tapered advection | 0.00000642 | 0.2073 | — | 21,662 | 10.386 |

The initial 1,408 km³ bound exceeds each fine disk ceiling but leaves both coarse comparisons unresolved. The original expectation also exceeds both revised ceilings using either tilted floor. The revised enclosures overlap. The tapered upper bound is above the normalized lower bound of 8.203 km³, so the two revisions cannot be ordered by these results alone. The radial subdivisions of the sector calculation and the cell counts of the disk meshes are different quantities.

The [annulus ledger](annuli.csv) explains the striking change from 24,835 to 97.156 km³. In the coarser normalized enclosure, the annulus with projected radii 6,144 to 12,288 km accounts for 97.53% of the total. Its absolute allowance falls from over 24,220 km³ to below 1.074 km³ when split. Such a large change concerns the tightness of a ceiling. It does not locate a deposit there. Both meshes cover the full authalic disk of 510,065,622 km², with the continuation boundary at 3.5354 km as a separate edge. The [coarse and fine receipts](ceilings.csv) retain both totals. Every coarse annulus dominates the sum of its two finer children.

## What each probability filter removes

The complete prior comprises 225,792 shape and covariance combinations per law. Each first prefix keeps the heaviest components through a cumulative probability of 0.99999, with a minimum count of 96. After renormalizing in that prefix, the next filter drops weights at or below $10^{-8}$. Each probability loss below is in parts per million of the corresponding full posterior. The [accounting table](filters.csv) also reports the second loss as a fraction of the prefix.

| Transport law | Prefix count | Final count | First loss | Additional loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Original | 9,221 | 9,118 | 9.995 | 0.996 | 10.991 |
| Planar normalization | 9,110 | 9,010 | 9.998 | 0.967 | 10.965 |
| Tapered advection | 9,439 | 9,237 | 9.994 | 1.792 | 11.786 |

A tiny loss of probability can hide an arbitrarily large contribution to expectation. The lower bounds on the complete expectation cannot simply be reused inside a subset. Instead take the [original retained sector probability](../continuous-volume/retained.csv) computed with 4,096 radial subdivisions. In the original model let $p_R$ be the mass of the retained set and $p_G$ the mass of any of the three nested populations. Multiply the retained probability lower bound at each threshold by $p_R/p_G$. Integrating this stepwise survival floor from zero to the largest threshold gives lower bounds on the original expectation of 1,509,136 km³ before screening, 1,509,151 km³ after the first filter and 1,509,152 km³ after both. The rarest threshold supplies almost all of these bounds.

For each revised law divide its unrestricted upper expectation by its own $p_G$. This follows from nonnegativity of the volume. No coincidence of the three laws’ retained sets is required. The revised subsets here use exact point conditioning with the specified selection rules, before any Monte Carlo draws.

## Which exceedance probabilities separate?

At threshold $T$ an expectation ceiling $U$ gives an upper probability $\min(1,U/(p_GT))$ by Markov’s inequality. The following common enclosures use the weakest of the three population bounds in each column. The [complete table](probabilities.csv) contains the separate values at both disk resolutions. All probabilities refer to strict exceedance of a continuous field volume.

| Threshold | Original lower | Planar normalization upper | Tapered advection upper |
|---|---:|---:|---:|
| 10,000 km³ | 0.00014477 | 0.009716 | 0.001039 |
| 1,000,000 km³ | 0.00002844 | 0.00009716 | 0.00001039 |
| Earth volume | $1.3931\times10^{-6}$ | $8.970\times10^{-11}$ | $9.588\times10^{-12}$ |

Earth volume is that of a sphere with the surface area of the WGS84 ellipsoid, about $1.08321\times10^{12}$ km³. This threshold tests extreme extrapolation. Both revised transport laws reduce exceedance probability at Earth volume. The tapered law also reduces it at 1,000,000 km³. The planar comparison at 1,000,000 km³ and both comparisons at 10,000 km³ remain inconclusive. These decisions hold in each of the three populations using the fine mesh. The coarse bounds separate only at Earth volume. Each revised ceiling at 10,000 km³ is below 0.025. Hence the 97.5th percentile under each revised model is at most 10,000 km³. The original lower bound there does not resolve that percentile.

## One additional subdivision

The initial comparison left the order of the two revised expectations unresolved. A [separately registered extension](refinement-design.md) bisected each of the 32 tapered annuli and doubled the bearing count to 128. The original tables stayed fixed. The [new whole-disk ceiling](refinement.csv) is below **4.523 km³**, while the earlier normalized floor exceeds **8.203 km³**. Therefore the complete point posterior gives a larger expectation under the original law than under planar normalization, and a larger one under normalization than under tapered advection. The latter ratio exceeds 1.81. This ordering follows from the inequalities on the continuous field. It requires no extrapolation of the change between numerical resolutions.

The [64 child annuli](refinement-annuli.csv) cover the same Earth area as before. For each parent the sum of its two children is below 92.75% of the previous allowance. The largest absolute reduction is over 0.708 km³ in the 6,144 to 9,216 km annulus. The new tapered ceiling is still far above its own 0.2073 km³ lower bound. The normalized lower bound applies to the complete mixture. Either filtering step could remove a disproportionate share of the expectation. The relative order of the revised **filtered** expectations remains open.

The [nine updated probability comparisons](refinement-probabilities.csv) use the same threshold and population transfers. The tapered ceiling in each population is below 0.00045231 at 10,000 km³, $4.524\times10^{-6}$ at 1,000,000 km³ and $4.176\times10^{-12}$ at Earth volume. The last two comparisons with the original remain separated. The first remains inconclusive. No additional refinement entered this test.

## Verification and reproduction

The [reconstruction](../../../benchmarks/wrapped_angular/enco_filters.py) uses a separate Gaussian whitening computation. It cross-checks the first selection against the production point screen and the second against the scalar conditioning likelihood. Both selected sets agree for each transport law. The largest total variation difference between corresponding normalized weights was below $1.24\times10^{-14}$. The archived prefix and final counts, first-stage mass, [retained mass](../enco-tail/point-wedges.csv) and final sorted weights also agree within rounding. An initial audit condition incorrectly read the pandas mode method in place of the column. It failed before any table was emitted. The check now reads the column explicitly.

Numerical inequalities refer to real arithmetic before binary64 rounding. Positive lower bounds read from earlier 12-significant-figure tables are multiplied by $1-10^{-11}$ to cover that output rounding. This adjustment cannot enclose all errors of floating-point computation. The tests include the strict second cutoff, different retained sets, very large omitted values and an isolated violation of the annulus subdivision inequality.

From a checkout containing the [frozen reference revision](../enco-tail/reproduce.md#restore-the-frozen-evidence), restore the historical inputs and single-thread environment as shown there. Run the current study code with those inputs.

~~~sh
python -m benchmarks.wrapped_angular.enco_filters --root "$old" \
  --case vesuvius-pollena-472 --output "$out/pollena"
python -m benchmarks.wrapped_angular.enco_pollena --root "$old" --output "$out/pollena"
python -m benchmarks.wrapped_angular.enco_pollena_refinement --root "$old" --output "$out/pollena"
python -m pytest -q tests/test_enco_filters.py tests/test_enco_envelope.py tests/test_enco_pollena_study.py
~~~

The successful one-thread filter and disk calculations took 18.52 and 85.56 CPU seconds respectively. The original run supplied the three Pollena tilt receipts as a single four-row CSV through the optional --tilt argument while the larger tilt study was finishing. The four rows in the complete tilt ledger match those inputs. Two deprecated pandas arguments have since been replaced by explicit checks and numeric conversions. The comparison table replay verifies the same values.

The [extension program](../../../benchmarks/wrapped_angular/enco_pollena_refinement.py) took another 112.83 CPU seconds. It verifies the four original SHA-256 digests against the published files before computing the separate 8,192-cell ledger. Its nine probability receipts preserve the original population masses. The two study stages use the same fixed survey and are development diagnostics.
