# Can we recover the Esquel plantation depths?

**No unique station assignments can be recovered from the two figures and the summary statistics.** In one admissible example, the same map symbol can carry 0.248 mm or 5.320 mm while every unrounded geographic rank correlation stays exactly the same. The publication nevertheless supplies an independent reason to distinguish retained beds from original fallout. In seven paired settings near Esquel, the average 2015 ash layer inferred from Table 2 is **2.413 mm under pines and 0.170 mm on grassland**, a ratio of means of 14.2.

[Publication, units and original figure readings](../../../sources/chaiten-2008/retention/README.md) · [Counterexamples](examples.csv) · [Counts](counts.csv) · [Conditional ranges](ranges.csv) · [Arithmetic checks](check.json) · [Code](../../../../benchmarks/andes_chaiten_retention.py)

## Scope of the measurements

[Tarabini, Gomez and La Manna (2019)](https://hdl.handle.net/11336/155406), pp. 103–109, describe 15 ponderosa pine plantations on flat sites (<5% slope), including seven near sampled grasslands. Five transects per plot and five caliper measurements per transect provide **within-plot** replication. The ash of interest is identified with Chaitén 2008. They distinguish the ash from overlying mineral material. Measurements approximately seven years later reflect interception, initial differences, loss, secondary accumulation, compaction and preservation. A thinner bed can reflect several of these causes, and a trap can receive redistributed ash.

Page 103 cites Finocchiaro (2011) for a mean of 6 mm immediately after the eruption on flat grassland in the region. There is no matched baseline for these plots here. Do not use the two later means to calculate percent loss or infer Chumildén's exposure in Chile. Differences in landscape, date, weather and cover are substantial. This is evidence that cover and retention can matter. It cannot apportion the large [Chumildén discrepancy](../west/challenge/README.md) between transport and local effects.

Table 2 gives **m³/ha**, which converts to mm by division by ten. The paired difference of means is 2.243 mm. From the two rounded standard errors alone the paired standard error can lie anywhere between 0.772 and 0.860 mm by the covariance bound, before allowing for rounding. The reported Wilcoxon Z of 2.37 is compatible with seven positive differences and no ties, without continuity correction. Under the exact symmetric-sign null with seven independent nonzero pairs the smallest possible one-sided p is 0.0078125, the smallest two-sided p is 0.015625. The printed p < 0.01 is sensitive to sidedness or test convention. We cannot reconstruct the raw paired test.

At 0.77 t/m³, the adopted ash density on p. 104, the smallest possible unrounded mass mean for grass that rounds to 1.70 m³/ha is 1.695 × 0.77 = 1.30515 t/ha. It just misses the upper rounding boundary for the reported 1.30 t/ha. The other seven volume/mass summary pairs admit 0.77. If allowing a different common conversion, intersecting the eight necessary rounding intervals leaves 0.76990771 < density < 0.76991150 t/m³, approximately. This is a check on printed arithmetic. It neither identifies a more precise physical density nor warrants adjusting a field value. See [conversion bounds](mass.csv).

## Constructive test

The [synthetic vectors](synthetic.csv) are mathematical witnesses, never measured values. Each row refers to a Fig. 5 mark. Each example assigns three unknowns to it, a possible decimal depth, hypothetical membership in the seven-site subset, and a compatible integer age in 2015. The evidence and assumptions are deliberately separated.

1. The age in 2008 and center readings come from [Fig. 5](../../../sources/chaiten-2008/retention/figure5.csv). Permit up to 1.5 vertical pixels of reading error, about 0.035 mm. We selected this tolerance while exploring possible solutions. A digital caliper resolution of 0.01 mm and an equal-weight mean of 25 readings would imply a 0.0004 mm lattice. This extra restriction is conditional. The publication does not specify that resolution.
2. Among all 6,435 seven-mark subsets, intervals for the sum and sum of squares permit eight under necessary moment checks. For mean μ, standard error s and sample size n, the sums are nμ and nμ² + n(n−1)s². We apply the rounded Table 2 volume constraints and Table 3 global extrema. Passing this initial screen alone does not establish feasibility. The eight possibilities are listed in [check.json](check.json).
3. To find counterexamples, we varied candidate depths within the reading intervals, minimizing deviations from reported forest and subset means and standard errors and Table 6's two t statistics. We perturbed the resulting grid values locally, retained examples meeting the rounding tests, and separately tested a tie. This search need not recover all feasible vectors. The published finite witnesses and verifier make the existence claims reproducible without stochastic optimization.
4. **Each** witness satisfies all Table 2 plantation ash volume and mass entries, Table 3 ash depth, volume and mass entries including both extrema, and both age summaries in Table 4. We allowed changes of six to eight calendar years. Adding exactly seven throughout would give 11 at the youngest end, versus the reported minimum of 12, and an average of 19.93 versus 19.87. The chosen age assignments are analytical, without any claim of stand-specific remeasurement.
5. All three satisfy the two age correlations and their standard two-sided t-approximation p-values at the published precision in Table 5. Ties receive midranks. In a plausible reconstruction of Fig. 5 and Table 6, regress log thickness on age in 2008 with an intercept. Exponentiate the intercept and propagate its standard error by the delta method. The scale, slope, both standard errors, both t values, indicated p-values and R² all match as printed. This checks a possible numerical account, without establishing the authors' software or fitting scale.

## Searching all assignments for each witness

The seven gray and eight white points in [Fig. 1](../../../sources/chaiten-2008/retention/figure1.csv) allow 7! × 8! = 203,212,800 assignments per witness. Geography gives three published Spearman coefficients for ash, 0.20 for latitude, 0.38 for longitude and −0.37 for vent distance. We use an assumed graticule registration and WGS84 distances. We test both signs of each coordinate because southern latitudes and western longitudes can be entered as magnitudes. Each calculation is conditional on the assigned symbol positions.

For each rank vector double the mean-centered midranks to make integers. Divide the appropriate dot product by the product of the two norms to get Spearman ρ. Enumerate partial dot products for the 7! and 8! sets separately and join complementary sums to every target that could round to the reported triple. Sorting the integer triples makes the join exact without holding 203 million permutations in memory. Selected examples are rechecked through a separate direct rank calculation. The main count requires absolute discrepancies strictly below 0.005. The inclusive count admits all exact halfway cases and hence can exceed the result of any single rounding convention.

| Synthetic depths | Membership in seven-site subset | Strict, pin tips | Including halfway values | Strict, snapped coordinate ties |
|---|---|---:|---:|---:|
| demo1 | A B C F G H I | 813 | 1,841 | 1,585 |
| demo2 | A C D F G H I | 645 | 1,676 | 1,562 |
| tied | A B C F G H I | 1,222 | 1,222 | 2,057 |

This table uses positive south and west magnitudes. Assignments are of distinct Fig. 5 labels. Marks C and D have equal synthetic depths in the tied case but different 2008 ages. The alternative position test averages selected nearly coincident x or y readings before ranking (see `geography` in the code). With signed longitude no assignment succeeds in these readings. Longitude and distance have almost the same ordering in this eastward cluster, while the printed coefficients have opposite signs. This is consistent with using west magnitude. It is not enough to choose a unique registration or a coordinate convention.

Most importantly, [examples.csv](examples.csv) gives **two allocations per witness with exactly the same correlation triple**, differing by more than a factor of 21 at symbol G1. For demo1 both give 0.19642857, 0.37857143, −0.37142857. One assigns A to G1 and the other G. Each retains the same marginal distribution, gray subset statistics, age regression and all other checks above. This refutes a unique map-to-plot assignment even within a narrow, explicitly stated family of reconstructions. [Ranges](ranges.csv) refer only to permutations of these examples. They are neither observational bounds nor a posterior distribution.

### What the printed p-values can tell us

We used the geographic **coefficients** in the join. On the usual n = 15 two-sided t approximation with 13 degrees of freedom, allowing ±0.005 in each printed coefficient gives 0.464–0.486 for latitude and 0.156–0.168 for longitude. Neither interval can round to the reported 0.30 or 0.15 respectively. Distance is compatible with 0.17. See [p-value checks](p-values.csv).

[Exact two-sided permutation tails](exact-p.csv) give a second diagnostic. With distinct geographic and ash ranks, latitude gives approximately 0.466–0.482 and longitude 0.161–0.165 excluding halfway coefficients. The discrepancy also survives the synthetic ash tie. For this diagnostic alone we use the **unrestricted** exchangeable permutation null, with no gray-subset constraint. A dynamic program appends one rank at a time to all subsets of the same cardinality. Each state records the integer dot-product frequency distribution. The final counts sum to 15!, remain symmetric, and count permutations of labels separately under ties. Neither test establishes the actual software, tie handling or complete-case counts used by the authors. The p-values do not rescue identifiability.

## Reproduction

Run from the repository root.

```sh
python -m benchmarks.andes_chaiten_retention --verify --exact
python -m pytest -q tests/test_andes_chaiten_retention.py
```

The optional `--figure5` argument checks marker centering against the [original JPEG](../../../sources/chaiten-2008/retention/README.md). Omitting `--exact` during verification checks the stored permutation table by digest and rederives the assignment counts. New evidence that would change the conclusion includes a station-keyed table or field notebook connecting the plots to dated observations. Even with those identities the seven-year interval would still matter.

## Recomputing the checks

The archived diagnostic JSON is pinned by SHA-256, including the hashes of all six comparison tables. The offline replay checks each table byte for byte. The separate reconstruction of unrounded floating statistics allows relative and absolute tolerances of 10⁻¹² to accommodate numerical library differences. Identifiers, counts, decimal strings, membership and digest values must match exactly. The original admissibility tests on each synthetic example still apply. Keep the reference edition unchanged when checking a different numerical stack.
