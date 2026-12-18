# Hōei 1707 opening white pumice, a matched survey comparison

**Keep the 93-site core as a development reconstruction.** Its geographic prediction loss is lower than that of the 69-site release, but almost the same improvement occurs by moving the original survey to a different vent. The volume is much less robust. Moving just that vent more than doubles the integrated median thickness. Only 11.6% of the core's integrated median lies in the measured convex hull. The exercises here cannot establish the mass near the craters or justify changing the public reconstruction by predictive score.

Throughout this study, “release” means the [4 cm Speedway edition](../../fuji-1707/README.md). The [later 3.5 cm edition](../../fuji-1707/speedway/README.md) keeps all 69 stations.

This is a study of preserved **A**, correlated with Ho-Ia. It excludes the rest of the eruption. The **98-site candidate** is the larger source survey used to define individual alternatives. Its name in the tables does not indicate a preferred release.

[Registered protocol](PROTOCOL.md) · [Source ledger](../opening-candidate/README.md) · [Geographic support](support.csv) · [Alternatives](alternatives.json) · [Computational receipt](results/receipt.json)

## Predictions at the same exposures

For each geographic holdout, score preserved-bed thickness in log centimetres at the same unchanged sites. All variants keep their assigned vent, recompute the continuation from training data and re-register new local map positions against eligible training ties. The [folds](folds.csv) and [targets](targets.csv) include excluded records, comparison groups and training distances. Negative log density and absolute log error are better when lower. Interval columns are the proportions captured by central predictive intervals. The final column repeats the loss on the stricter subset with separately measured A and B.

| Survey and origin | Loss | Absolute log error | 50% | 95% | Split loss |
|---|---:|---:|---:|---:|---:|
| Release 69, original | 1.201 | 0.643 | 0.508 | 0.907 | 1.307 |
| Same 69, opening | 0.709 | 0.357 | 0.636 | 0.941 | 0.834 |
| Revised 2011 KML, opening | 0.703 | 0.355 | 0.636 | 0.941 | 0.825 |
| Core 93, opening | 0.720 | 0.384 | 0.576 | 0.924 | 0.868 |
| Broader 98, opening | 0.699 | 0.364 | 0.593 | 0.924 | 0.843 |
| Core without 1984 map additions | 0.746 | 0.376 | 0.610 | 0.924 | 0.903 |
| Core without GSJ additions | 0.663 | 0.367 | 0.568 | 0.924 | 0.772 |

The primary contrast averages over **59 groups of 63 targets**. Compared with the release, the core lowers mean loss by 0.481, with lower loss in 51 groups. Equal site weighting gives a 0.501 reduction. Restricting to 33 split targets in 32 groups still gives a 0.439 reduction, but 95% inclusion there drops from 87.5% to 84.4%. Changing just the vent improves 54 of the 59 groups. The broader 98 improve on the core by 0.021 in mean loss but win just 21 groups. A few large gains outweigh more numerous small losses. Removing GSJ gives the lowest geographic group loss of the seven. That is evidence against a claim that every new source improved prediction. It does not by itself disprove the logs.

A [separate check of regional sensitivity](REGIONS.md) keeps the original fits. At a common opening origin, omitting a single region from evaluation can reverse the small difference between 93 and 69. Two nearby pairs span the boundary of regions 2 and 3. The held companion was kept out of training on both sides. The [source profiles](../opening-profiles/README.md) show how the integrated near-vent thickness changes with the origin.

These are matched tests within a shared historical collection. They reuse overlapping training data. The record selection and reinterpretation work involved all the surveys. There are neither 495 independent test sites nor independent source replicates here.

* **Regional failures persist.** Across geographic regions 0–3 the respective site losses for release and core are 2.583 and 1.750, 0.535 and 0.352, 0.530 and 0.319, and 1.560 and 0.721. The core misses four of thirteen exposures above its upper 97.5th percentile in region 0. For F5 (001) it gives a median of 5.53 cm against 25. At Tarōbō (002) the measured 45 cm is even farther from the core median 13.0 than from the released survey's 15.5. A higher average score cannot validate this thick end.
* **Separate GSJ source test.** With all eight additions held out together, release, release at the opening, core and broader candidate have losses 0.468, 0.410, 0.495 and 0.475. For the five clearer logs the core's 0.541 exceeds the release's 0.472. For the three broader assignments the core gives 0.419 against 0.462. These tiny, selected subsets cannot adjudicate the contact.
* **Beyond 50 km.** Two unchanged records can be scored. At 070 the observed 2 cm exceeds 1.31 cm under the release and 1.37 cm under the core. At Ichihara 076 the reported 0.5 cm exceeds 0.145 and 0.168 cm respectively. Both observations remain within each model's central 95%. A lower mean loss at two distal sites gives little assurance about a global tail.

[Individual predictions](results/predictions.csv) · [Matched changes](results/paired.csv) · [Scores and group counts](results/scores.csv) · [Training checks](results/fits.csv)

## Where the integral depends on unmeasured ground

Each volume column integrates a **pointwise** thickness quantile over Earth, in km³. These are separate surfaces. The interval they span is not a posterior probability interval on the deposit volume. The last three columns show percentages of each median sum lying in the projected convex hull, closer to the source than the first measured radius outside the hull, or beyond the last radius. The remaining mass lies outside the hull between those radii, including unsampled directions. The classification prioritizes the hull and uses ordinary projected LAEA distance. A coarse mask or an interpolated neighbourhood within the hull need not represent real local support.

| Survey | q25 | Median | q75 | In hull | Inner | Far |
|---|---:|---:|---:|---:|---:|---:|
| Release 69, original | 0.1595 | 0.2439 | 0.4004 | 14.6 | 44.5 | 32.7 |
| Release 69, opening | 0.3663 | 0.5446 | 0.8371 | 7.6 | 73.6 | 15.2 |
| Revised KML 67, original | 0.1882 | 0.2897 | 0.4729 | 12.3 | 53.8 | 27.3 |
| Revised KML 67, opening | 0.3693 | 0.5528 | 0.8552 | 7.3 | 74.4 | 14.9 |
| Core 93, opening | 0.2232 | 0.3393 | 0.5435 | 11.6 | 58.0 | 24.7 |
| Broader 98, opening | 0.2919 | 0.4328 | 0.6700 | 9.8 | 67.4 | 18.6 |
| Split-only 37 | 0.2658 | 0.4015 | 0.5970 | 3.7 | 87.9 | 6.8 |
| Split requirement inside 4 km | 0.2506 | 0.3813 | 0.6074 | 10.0 | 63.5 | 21.7 |
| No stations inside 4 km | 0.1936 | 0.2993 | 0.4904 | 12.4 | 53.3 | 28.3 |

The core's 58.0% inner contribution corresponds to about 0.197 km³. Spread over the 2.42 km disk it would average over 10 m. The core has seven observed sites inside 4 km, none closer than the digitized 20 cm mark B036. There is a gap of 283° in sampled bearings. An extremely thick inferred unsampled centre is a reason to investigate the source model and burial, erosion and crater geometry. Neither the 45 cm survey maximum nor a whole-deposit thickness elsewhere is a prior upper bound on its shape. The first study led to a separate [registered study of the inner profiles](../opening-profiles/DESIGN.md).

[All 129 full surveys](results/surveys.csv) · [Volume partitions by rule and quartile](results/allocations.csv) · [Contrasts against 98 and 93](results/effects.csv) · [Site predictions and six reach levels](results/probes.csv.gz)

## Which source choices matter?

All numbers in this section are integrated median maps in km³ unless specified. The controlled changes below start from the 98-site 0.4328 case. An alternative can affect a locality, angular coverage, inferred source or tail quite differently. The [predeclared flags](PROTOCOL.md) identify 11 of the 128 contrasts to that parent with at least a 20% integral change, eight with at least a factor of two at a fixed candidate site, and six with a 1 cm reach flag. Each flag count refers to comparisons, not observations. The reported 1 cm reach statistic is the farthest sampled grid point meeting the level on a ray. It is discretized and may skip crossings.

* **Origins.** The original coordinate gives 0.3639. Crater II gives 0.4873 and III 0.4109. A separate terrain registration of the same opening star gives 0.4337. The large original-origin shift in the 69-site case is not a universal scaling factor. Finer registration of the star does little to resolve the geological source of A.
* **Survey families and duplicates.** Without the 1984 additions the broader input gives 0.5744. Dropping just local marks gives 0.5726, while dropping just regional marks gives 0.4336. Removing just B036 gives 0.4958. Keeping raw rather than adjusted local map positions gives 0.4188. The alias alternatives span 0.4184 to 0.4611. Tarōbō alternatives span 0.4115 to 0.4356. Differences in duplication and phase matter even where no flag fires.
* **Makuiwa.** Omitting MK-1 (062) gives 0.4036, MK-3 (061) gives 0.3887, both 0.3423. Removing just the three broader GSJ assignments gives 0.4306. The joint five removals yield the core's 0.3393. Restoring disputed 40 (MK-4), 60 (MK-2) and the MK-5 record individually gives 0.4133, 0.4686 and 0.4773. Restoring all three gives 0.4648. The distinct MK-4 observations of 7 and 70 cm instead give 0.2782 and 0.4272 if each is forced to represent A. The reassignment to probable B remains a [stratigraphic judgment](../baba-2022/README.md).
* **Disputed map labels.** B067 is a 50 cm observation with unresolved identity. Its geographic comparison does not securely link it to MK-2. Replacing MK-1 or MK-3 by that mark at its own registered location gives 0.4612 or 0.4479. Keeping their later locations but substituting 50 cm gives 0.4655 or 0.4551. B065 as 45, 65 or at its original graticule location gives 0.4694, 0.4907 or 0.4671. Accepting both B065 and MK-5 gives 0.5019. These counterfactuals cannot identify an exposure by fitting it.
* **Distal control.** Keeping the literal 0.02 cm at Hongō instead of the site account's approximately 0.2 cm gives 0.3654. Omitting Hongō gives 0.3876, omitting Ichihara gives 0.4550 and dropping both gives 0.3598. On the release-origin Ichihara ray the 1 cm reaches shorten by 14, 11 and 17 km respectively for the literal, Hongō omission and joint omission. Requiring the explicit split throughout shortens it by 30.5 km while discarding all measurements beyond 35 km.
* **Composite beds.** Entering the two mixed beds as upper limits gives 0.4344, the 78 cm whole bed 0.4328, Yubune 0.4321 and Midono 0.4331. Weak response to these particular constraints does not validate the upper-limit likelihood for a measured sum or reclassify it as a measured part.

Against the 69-site release, the core integral rises 39.1% and the broader integral rises 77.5%. At B036 the corresponding fitted thicknesses rise by factors of 4.32 and 5.10. Five and four of the 98 fixed points respectively have factor-of-two changes. Neither comparison triggers a 5 km change in the 1 cm reach. A similar map extent can conceal a very different proximal contribution.

## Reproduction

All planned units completed. The [numerical comparisons](results/numerics.json) pass, including the core map integrals within 1.1 × 10⁻¹² relative across solvers. All complete surveys passed both model and Earth refinement criteria. The maximum relative refinement change was 1.46 × 10⁻⁵ or less. The largest support-share shift was under 0.47 percentage points. The 169 accelerated units and four reference replays took about 1,564 CPU seconds on the original machine. Time depends on the retained mixture size and load. Use the [registered protocol](PROTOCOL.md) to reconstruct the two input folders and the original test roster. Summaries alone support the short tests.

```sh
python -m pytest -q tests/test_pacific_hoei_plan.py tests/test_pacific_hoei_study.py tests/test_pacific_hoei_review.py
```

For a fresh replay use the repository dependencies in an active Python 3.11+ environment. Run from the project root in a clone with the registered engine revision. Keep the current benchmarks and data, loading the older model separately. The following assumes a new scratch engine folder. Use the same path after interruption. The CSV and fit builders check hashes before reuse.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
engine="$PWD/results/pacific/engine-6888b9d7"
mkdir -p "$engine"
git archive 6888b9d71894f46ac6c8352ff9f99aaf3bcdee97 src | tar -x -C "$engine"
test -e "$engine/data" || ln -s "$PWD/data" "$engine/data"
export PYTHONPATH="$engine:$PWD"
python -P -m benchmarks.pacific_hoei_variants --verify --work results/pacific/hoei/opening/inputs
python -P -m benchmarks.pacific_hoei_folds --verify --work results/pacific/hoei/opening/folds
python -P -m benchmarks.pacific_hoei_study --remaining | xargs -r -n 8 python -P -m benchmarks.pacific_hoei_study
python -P -m benchmarks.pacific_hoei_study --backend reference --remaining | xargs -r -n 4 python -P -m benchmarks.pacific_hoei_study --backend reference
python -P -m benchmarks.pacific_hoei_review --verify --out data/audits/fuji-hoei-revision/opening-study/results
```

For one unit, pass its ID directly, for example `python -P -m benchmarks.pacific_hoei_study core`. A first call with `--remaining` prints missing IDs without fitting. For a temporary partial summary use `python -P -m benchmarks.pacific_hoei_review --partial`. The final verifier checks the published hashes and recomputed numerical content at 10⁻⁸ relative and 10⁻⁹ absolute tolerance. Exact strings, flags, keys and row counts must agree.

[Model runner](../../../../benchmarks/pacific_hoei_study.py) · [Summary builder](../../../../benchmarks/pacific_hoei_review.py) · [Model tests](../../../../tests/test_pacific_hoei_study.py) · [Summary tests](../../../../tests/test_pacific_hoei_review.py)
