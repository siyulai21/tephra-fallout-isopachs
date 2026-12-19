# Calbuco 2015 · could the map predict seven thickness limits together?

**Even with local variation and observation scatter, the spatial model gave these seven inequalities a joint probability of about 3.81 × 10⁻¹⁴.** Treating the seven predictions as independent makes that probability 33 times too large. A simple model that ignores location gave 2.39 × 10⁻⁷. The contrast directs attention to the field records, especially three dated 30 April.

**These sites were selected because the map already disagreed with them.** The [earlier six fits](../README.md) exposed both the observations and the smooth field. The [plan](PLAN.md) fixed the calculations before joint scoring. It cannot undo that selection. These probabilities describe seven specified crossings of fixed thresholds given 198 other readings. They give neither the chance of finding a discrepancy somewhere in the survey nor a test of which model forecasts better in general. The catalogue, maps, volumes and [separate two-site design](../pair/PLAN.md) are unchanged.

![Individual crossing probabilities under both models, with the three 30 April readings grouped together. CAL022 is the exception where the spatial model gives a larger probability.](probabilities.svg)

[Source and station audit](../../ledger/README.md) · [Likelihood ratio calculation](ratio.json) · [Direct integration](conditional.json) · [Screening counterexample and bound](SCREEN.md) · [Replay](#replay)

The [selection follow-up](../selection/README.md) varies every sign and refits the map. It compares the named sites with a search across eight or ten sites under explicit hypothetical reporting rules.

## What was actually recorded?

**Contains data supplied by UKRI.** [Van Eaton et al. (2016)](https://doi.org/10.1002/2016GL068076), Table S3 and companion sheets, [BGS accession 114389 and file hashes](../../sources/), [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The [crosswalk](../../ledger/REPLAY.md) uses [Mingari et al. v1](https://doi.org/10.5281/zenodo.7259531), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The signed experiment restores eight qualifiers on the older 205-site input, keeping its coordinates, intervals, unresolved CAL093 scale and other choices fixed.

A reader received only the source files, the eight Excel row numbers, the target of 22–23 April combined fallout and instructions to check identity, units, dates and physical comparability. The sample itself could signal unusual reports. The reader saw no proposed values, ledger or model results. The first answer was saved before comparison. The first five columns below preserve that reading, with whitespace trimmed and the crosswalk prefix added. The last two show the predicted probabilities on withholding seven reports **together**. Each row scores just its own inequality, without conditioning on any of the other six held reports.

| S3 row | Station | Measured in 2015 | S3 limit (cm) | Companion preserved limit (mm) | Spatial | Ignoring location |
|---:|---|---|---:|---|---:|---:|
| 11 | V-Cz.9 | 28 Apr | >3 | No match | 2.98% | 24.8% |
| 19 | V-Cz.17 | 29 Apr | &lt;1 | No match | Training | Training |
| 21 | V-Cz.19 | 30 Apr | &lt;0.01 | No match | 0.0768% | 1.27% |
| 22 | V-Cz.n.a.1 | 30 Apr | &lt;0.01 | No match | 0.573% | 1.27% |
| 23 | V-Cz.n.a.2 | 30 Apr | >1 | No match | 0.641% | 45.3% |
| 32 | V-CAL022 | 2 Jul | &lt;0.05 | &lt;0.5 | 9.03% | 7.88% |
| 48 | V-CAL039 | 4 Jul | >1.5 | >15 | 16.7% | 37.2% |
| 53 | V-CAL044 | 4 Jul | >1 | >10 | 9.97% | 45.3% |

### Comparison on 17 December 2026 UTC

The director verified the two workbook hashes, the cells in S3 columns A–E and the [station matches](../../ledger/stations.csv). Identifiers, signs, units and dates agreed. Only the July stations matched the companion by both ID and coordinates. In `CalbucoMapLocs` rows 23, 40 and 45, D is blank, E gives a numerical boundary and F preserves the inequality. `CalbucoMapDistalGS` rows 15 and 20 repeat the latter two. Counting a repeat as another observation or reading E as an exact depth would be misleading. The reader also recovered the tenfold CAL093 conflict and the distinction between original and preserved depths at CAL112. See [the competing interpretations](../../ledger/README.md).

Measurements came 5–72 days after 23 April. No surface description, observation hour or independent pulse assignment for these eight establishes comparable original thickness. The reader would keep the dates and preservation uncertainties separate. We agree and use pooling only to test the existing observation model. An upper limit can include an absence in the field, whereas this log-depth model only represents positive amounts. The observed event is crossing a threshold. The probability that a field worker would report a sign is unknown.

## Does the timing explain the contrast?

Splitting the targets by date **after** seeing the joint result gives the following exploratory comparisons. All use the same 198 training records, including later observations. Only the scored inequalities change. The groups overlap.

| Target observations | Spatial, direct integration | Ignoring location |
|---|---:|---:|
| All four April targets | 1.02 × 10⁻¹⁰ | 1.80 × 10⁻⁵ |
| Three on 30 April alone | 3.39 × 10⁻⁹ | 7.26 × 10⁻⁵ |
| Three in July alone | 1.58 × 10⁻³ | 1.33 × 10⁻² |
| Closest opposing pair, Cz.n.a.2 and CAL022 | 4.10 × 10⁻⁵ | 3.57 × 10⁻² |

The [closest opposing pair](../../ledger/opposites.csv) is 6.382 km apart but 63 days apart. Even setting aside all three July **targets**, the two reports below 0.01 cm and one above 1 cm on 30 April remain hard to predict together. This weakens an explanation based solely on late visits to those three July targets. Different surfaces, the smaller 30 April pulse, reworking, threshold selection or an inadequate spatial model could still matter.

**Next evidence.** Seek original logs or dated photographs at Cz.19, Cz.n.a.1 and Cz.n.a.2. Do the hours place the measurements on the same side of the 30 April pulse? Was the same surface sampled and what established a trace or minimum? Independent documentation of measurement protocol and bed identity would discriminate better than more digits in these scores.

The [30 April follow-up](../../timing/README.md) found airborne ash before the third pulse and could not date the visits. With the training data fixed, [adding material alone](../../timing/CEILING.md) leaves the probability of these three reports at most about 5.70 per million. This limit depends on both low readings remaining upper bounds and on reported amounts never decreasing.

## How the probabilities were checked

The [design](PLAN.md) was committed at `0934005b1681e0d4585637b902bf7207e021a833`. We held all 205 positions fixed for the crosswind-polar continuation and prior, then trained on 137 exact log depths, 60 intervals and the Cz.17 upper limit. V-CAL002 and V-Cz.18 remain outside this experiment. The [builder](../../../../../../benchmarks/wrapped_angular/calbuco_qualifiers.py) checks the signed edition. We joined by ID and original CSV row because the engine reorders sites. S3 and input row numbers differ.

1. **Spatial model.** The [primary calculation](../../../../../../benchmarks/wrapped_angular/calbuco_withheld.py) divided the integrated likelihood of the training data plus the seven inequalities by that of training alone. Both use the same 933 components selected on training, including their prior weights. Expectation propagation provides proposals. Importance corrections account for the bounded observations. At each resolution we divided the means of the two sets of eight independently scrambled Sobol estimates on the likelihood scale. For individual sites we averaged conditional normal tails over training completions with corrected weights. The smooth regional surface, bed with correlated local variation and observation with additional independent scatter have different variances. Only the last answers the observation question.
2. **Independent calculation.** A second analyst saw the plan, builder and engine but no scores or primary implementation. Their [direct calculation](../../../../../../benchmarks/wrapped_angular/calbuco_direct.py) conditions jointly on each completed training vector. It subtracts the log thresholds, reverses upper-limit signs and factors the signed covariance by Cholesky decomposition. Each step multiplies the path weight by the next conditional normal tail and samples from that truncated normal for the remaining steps. Average 16 paths per completion in each order and average the eight normalized estimates with seeds 29001–29008. Training, geometry and screening assumptions are shared. The likelihood uses small diagonal additions as detailed in [the bound](SCREEN.md). Direct prediction adds 10⁻⁹ to the training diagonal only when conditioning. The first estimate was 3.81150 × 10⁻¹⁴. Adding calendar subsets with a separate random stream preserved the original joint and marginal results.
3. **Control.** Fit independent normal log depths to the same training densities and event probabilities, ignoring coordinates. The fitted mean is −0.232802 in log cm and standard deviation 1.955041. A separate solution of the two likelihood score equations agreed within 0.000001 for both. This broad distribution includes real geographic variation. We used its fitted parameters without averaging over parameter uncertainty. Its log probability of −15.24824 exceeds the spatial value by 15.65 natural log units, a factor of about 6.26 million on the probability scale. Selection can strongly favor a broad control at sites where the map already disagrees.

| Completions per scramble | Matched log ratio | Numerator screened anew | Direct, S3 order | Direct, reverse |
|---:|---:|---:|---:|---:|
| 4,096 | −30.898652 | −30.898662 | −30.898074 | −30.897511 |
| 16,384 | −30.898635 | −30.898638 | −30.898169 | −30.898248 |

All planned checks passed the 0.1 log unit tolerance and the contrast cleared the factor-of-two rule. At the finer setting the matched log range across scrambles was 0.000114. The direct forward range was 0.00313 with estimated standard error 0.00037. These describe numerical variability. The largest log change in an individual observation probability between resolutions was 0.000608 and the largest difference from the direct estimate at high resolution was 0.000352 or less. The smallest relative effective sample size across the primary runs exceeded 0.99962. The maximum expectation propagation residual of 2.99902 × 10⁻⁶ was close to its 3 × 10⁻⁶ cutoff. The [controls](../../../../../../tests/test_calbuco_withheld.py) include bivariate normals with positive and negative correlations.

**Why dependence matters.** The product of seven marginal probabilities was 1.261 × 10⁻¹². Removing conditional correlations first, then averaging the products over the shared posterior, gave 1.233 × 10⁻¹². Both are far above the joint value. Conditional dependence accounts for most of the difference in this calculation.

**Where the approximation fails.** Screening the numerator separately kept 900 components, 888 shared with training. A reviewer challenged whether agreement of the two screens protected extreme tails. One omitted component alone outweighed the estimated retained smooth-field tails at Cz.9 and Cz.19. Do not use the retained smooth or local columns as full-mixture estimates. A subsequent [bound over all 224,859 omitted components](SCREEN.md) limits the estimated screening effect on the **observed joint** log probability to about −0.000078 to +0.000341, conditional on the retained integrals. This is a separate check from integration error.

### Reading record

Both first readings used the [independent review instructions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at the design revision and separate temporary directories. The source reader checked literal qualifiers, exact IDs and coordinate pairs, calendar days, unit conversions and alternative matches within five minutes and 30 CPU seconds. The numerical reader had ten minutes and 360 single-thread CPU seconds, checked independent and bivariate controls and used the 0.1 log unit criterion. Both stopped before comparison. Original scratch records may be unavailable elsewhere. Their SHA-256 identifiers are `95bf9b2b406c06e08a92613a9aaa97f56b5ed71f1be49850ff7bc9c1bcf021b0` for the source answer and `a804f144220a5de029017548a221d939abeb34800e44f9b3935516974b545575` for the numerical reader's manifest. The tables above, [numerical record](conditional.json) and source locators preserve their substantive findings. Neither exercise adds an independent field survey.

## Replay

Use the full checkout with [tested dependencies](../../../../../../requirements-tested.txt) from the root. The archived run used Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1 and pyproj 3.8.0. Run the [source comparison](../../ledger/REPLAY.md) with authorized copies for primary verification. The first two commands check the ledger and exact days. Without the workbooks omit those two commands and use the recorded reports. No workbook is bundled.

~~~sh
python -m benchmarks.wrapped_angular.calibration_calbuco_study --verify --workbooks "$WORKBOOKS"
python -m benchmarks.wrapped_angular.calbuco_withheld --check-dates "$WORKBOOKS"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_calbuco_withheld.py
ref=comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/withheld
fresh=$(mktemp -d)
python -m benchmarks.wrapped_angular.calbuco_withheld --output "$fresh/ratio.json"
cmp "$fresh/ratio.json" "$ref/ratio.json"
python -m benchmarks.wrapped_angular.calbuco_direct > "$fresh/conditional.json"
cmp "$fresh/conditional.json" "$ref/conditional.json"
python -m benchmarks.wrapped_angular.calbuco_screen > "$fresh/screen.json"
cmp "$fresh/screen.json" "$ref/screen.json"
python -IS benchmarks/calbuco_withheld_figure.py > "$fresh/probabilities.svg"
cmp "$fresh/probabilities.svg" "$ref/probabilities.svg"
~~~

The [screen calculation](../../../../../../benchmarks/wrapped_angular/calbuco_screen.py) and [chart](../../../../../../benchmarks/calbuco_withheld_figure.py) use the archived ratio file. Compare that first. A fresh single-thread replay reproduced all four outputs byte for byte in about a minute. Across installations check input fingerprints, component identities, solver diagnostics and the decision tolerances before interpreting a numerical difference.
