# A western exposure outside the 328-site reconstruction

The original packet retains its release wording. Its geographic coverage is an [average across blocks](../../../../../comparisons/coverage.md).

The [separate inclusion study](../influence/README.md) measures the effect of fitting this estimate. The predictions below precede its inclusion.

[Evidence checklist](../CHECKLIST.md) · [Exploratory plan](../PLAN.md) · [Original fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-west/before) · [Calculation](../../../../../benchmarks/andes_chaiten_challenge.py) · [Receipt](receipt.json) · [Checksums](SHA256SUMS)

**Chumildén is a large local discrepancy even after allowing a new bed to vary around the modeled field.** The [field report, pp. 66–67](https://www.ign.gob.ar/descargas/cnuggi/chaiten.pdf#page=66), estimates about **2 mm** of fine ash by 2 June 2008. The 328-site survey gives a new-bed median of **0.00839 mm** at the named settlement, a factor of **238** below that estimate. Among 462 positions in the wider census locality, including its sampled boundary, even the largest pointwise 97.5th percentile for a new bed is **0.185 mm**.

The report was discovered after the 328-site field had been fitted. Five nearby latent predictions had already been examined when the [analysis plan was recorded](https://github.com/siyulai21/tephra-fallout-isopachs/commit/0ef5b62cfc94879e51d24f535e41266ef6ae640a). The tests below were specified after seeing that initial discrepancy. Selection, unknown plot, uncertain timing and the presence of gusts moving ash all limit what can be inferred. In particular none of these tail probabilities measures the chance that the report is wrong.

![Pointwise predicted thickness ranges are far below the reported 2 mm. Held-out beds show severe errors elsewhere, including a set of similar tail probabilities.](comparison.png)

## What the comparison asks

The **latent field** is the smooth modeled thickness. The **new bed** adds the fitted local, spatially correlated term and independent observation variability. For models with a correlated local term, this includes conditioning on nearby observations. Both targets use the same frozen 328-site fit. We have no calibrated measurement uncertainty specific to this field estimate. The comparison asks what the fitted observation model would have allowed at a given site, conditional on a comparable deposit. Anomalous focusing, preferential retention, wind import or loss, and unequal accumulation periods could invalidate that assumption.

The pointwise central 95% intervals at the settlement are 0.000902–0.0919 mm (latent) and 0.000773–0.0987 mm (new bed). The respective medians are 0.00872 and 0.00839 mm. A bed median can differ from a latent median because of the local term and mixture. Changing the geographic proxy alone has little effect. The label for the parent locality, 2.30 km away, gives 0.0114 mm with an upper percentile of 0.119 mm. [All eight named predictions](named.csv) and [geographic checks](../positions.csv) include several coastal names purely to test geography. The cape fails the separate land mask. Neither it nor the cove, light, school or geodetic mark is a documented exposure. The ship at Talcán contributes no quantitative test.

## How far could position uncertainty move the answer?

The following entries for a region are the **largest pointwise** values on its 250 m screen. Individual columns can peak at different positions. The extra thresholds divide or multiply the reported value. They are diagnostic scales, with no claim that the report has a particular error distribution.

| Support | Bed median (mm) | Bed 97.5% (mm) | ≥ 0.5 mm | ≥ 1 mm | ≥ 2 mm | ≥ 4 mm |
|---|---:|---:|---:|---:|---:|---:|
| Settlement | 0.00839 | 0.0987 | 0.00102 | 0.000223 | 0.0000430 | 0.00000701 |
| Entity | 0.0110 | 0.1189 | 0.00137 | 0.000291 | 0.0000549 | 0.00000869 |
| Parent locality | 0.0213 | 0.1852 | 0.00293 | 0.000583 | 0.000104 | 0.0000153 |
| Land within 5 km | 0.0171 | 0.1558 | 0.00211 | 0.000433 | 0.0000790 | 0.0000120 |

* **Scope and discretization.** The 2024 census entity and parent locality span 5.82 and 22.44 km². The latter also covers other land including Cheñiche. We centered a lattice in the model's Lambert azimuthal equal-area plane on the settlement, retaining 94 or 360 census grid centers and sampling polygon boundaries at intervals up to 250 m. The third screen contains 527 centers on land within 5 geodesic km using the project's [full-resolution GSHHG 2.3.7](../../../../../src/empirical_isopach/assets/shorelines/README.md). These are modern location sensitivities. They do not reconstruct the 2008 settlement, exposure support or coastline.
* **Resolution check.** At 500 m the highest bed 97.5th percentiles were 0.1186, 0.1852 and 0.1552 mm respectively. Halving the spacing changes none of the qualitative conclusions. Even the 0.5 mm comparison remains well above all sampled pointwise intervals. The [regional table](regional.csv) distinguishes cell-center averages from extrema evaluated over grid and outline. Averages have no assumed plot-location probabilities. These are sampled extrema without certification between nodes. [All 766 distinct locations](nodes.csv.gz) retain membership flags for each grid and boundary.
* **Searching for a local maximum.** A pointwise probability differs from the chance of finding a high value somewhere in a region. In [two sets of 4,096 coherent latent fields](latent-maxima.csv), the pooled 97.5th percentiles of the sampled maxima are 0.104, 0.169 and 0.144 mm respectively. The wider locality has one draw reaching 2 mm in the first set and none in the second. Neither of the other two regional screens has such a draw. At 0.5 mm the wider locality has 11 and 5 exceedances. These small, variable counts cannot distinguish rare probabilities accurately. Even at the settlement the two sampled upper percentiles are 0.0932 and 0.0803 mm versus 0.0919 by direct mixture calculation. Monte Carlo variation also explains why a sampled maximum quantile can fall below the largest directly evaluated pointwise quantile. No maximum of independently noisy beds was computed. It would depend on the unknown number and spacing of actual exposures.

## Check against real spatial failures

Among the [275 point estimates](block-points.csv.gz) in each frozen spatial holdout design, none has a larger absolute log ratio to its predictive median than Chumildén, for either target. Minima, ceilings and intervals are excluded from this point comparison. The largest reported-to-bed median ratios are 32.5 in the geographic design and 204.9 in the quadrant design. The latter is a 1.25 mm reading at `W-09-01`, 326 km northeast of the vent.

The model's very small upper tails must be read skeptically. **87 of 275** geographic and **106 of 275** quadrant predictions miss their nominal central 95% bed intervals. The geographic split misses 65 high and 22 low, the quadrant split 102 high and 4 low. Of the geographic predictions, **16** have upper-tail probabilities as small as Chumildén's. All 16 occur in fold 3 within 49.76–62.38° from north, 156–406 km from the vent. The one such quadrant miss is `W-08-08`, also among those 16. Their shared geometry and training sets make them strongly dependent. [Counts](block-comparison.csv) can be checked by joining each evidence ID to [the survey ledger](../../localities.csv).

These failures show how strongly a missing azimuth can affect this fit. Unlike the all-site pre-inclusion prediction at Chumildén, each block prediction withholds many sites and may remove close constraints. Both are tests of an opportunistic survey with strong spatial sampling bias. The counts warn against trusting the tails as calibrated frequencies. They supply no correction factor for this settlement.

## Scientific interpretation

The nearest accepted point, `A5c-354` (F30), is 26.58 km from the settlement and 17.71 km from the vent at bearing 20.50°. Chumildén lies 37.20 km from the vent at bearing 339.26°. The earlier survey has no station beyond 25 km in any of the three sectors centered on W, NW and N. [Coverage after inclusion](../coverage.csv) adds just one. A plume reaching the western coast during an episode poorly represented by the other sites would therefore be difficult to reconstruct. Multiple episodes with changing winds are a particular problem for a single composite field. No amount of evaluating the same field on a finer lattice recovers missing directional observations.

Alternatively, the 2 mm could be an unrepresentative local deposit, the wind could have concentrated ash before the visit, or the dated survey and the new observation could sample different falls. An earlier collection can also miss later fallout and a later collection can lose an early deposit. The original report provides no plot, exact accumulation period, collector efficiency or local correction. Accepting an approximate observation and testing its influence is a conditional modeling choice. A post-inclusion fit cannot validate that choice. The [transport investigation](../transport/PLAN.md) was designed after this comparison and is independent of the numerical fit.

## Reproduce

From the repository root, verify the archived inventory, plan and signed model identities, reconstruct grid membership, and recompute the tabulated point summaries and comparison counts without refitting.

```bash
python -m benchmarks.andes_chaiten_challenge --verify
python -m pytest -q tests/test_andes_chaiten_challenge.py
python -m benchmarks.andes_chaiten_challenge_plot --output /tmp/chaiten-check.png
```

For a complete comparison use the model source at `5570b366e13399526e18171dbd93b0278c415418`, the archived [328-site input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-composite-fitting.csv) and the signed packet. The following reads the historical `src` tree and bundled catalog index from Git. The fitting table remains in the current checkout. Use the current benchmark scripts and dependencies with Python 3.11 or later.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
engine=$(mktemp -d)
git archive 5570b366e13399526e18171dbd93b0278c415418 src data/datasets.json | tar -x -C "$engine"
PYTHONPATH="$engine:$PWD" python -P -m benchmarks.andes_chaiten_challenge \
  --signed comparisons/wrapped-angular-covariance/chaiten-west/before --verify
```

This path compares bytes, including simulations and compressed data. Platform, eigensolver and dependency changes may affect the exact replay. Omit `--verify` and pass `--output results/chaiten-check` to inspect a separate recomputation. For a new reconstruction and holdout fits without the saved posterior use `python -m benchmarks.andes_chaiten_challenge --from-input --output results/chaiten-fresh`. That path records the engine actually used and cannot establish identity with the earlier field by itself.

The signed path restores the new-bed process by fitting again, retaining the original local-direction continuation and accelerated backend. Mixture ordering, design, geometry and training row identities are checked. [All maximum absolute differences](receipt.json) in weights, coefficient means and covariance entries were **zero**. The saved posterior supplies the latent mixture. At each location we evaluate lognormal mixture probabilities directly from conditional means, variances and weights. A separate survival-function implementation cross-checks the first 96 locations at 2 mm. Two new sets of stratified coefficient draws (seed 72821) share each shape and coefficient realization across locations. This larger bank replaces the small map illustration bank for the maxima calculation only. The exact pointwise summaries do not use these simulations.

**Spatial data credit.** Instituto Nacional de Estadísticas de Chile (INE), Censo de Población y Vivienda 2024, layers 0, 7 and 9, and GeoNames 3884914 and related names. See [original sources, changes and terms](../../../../sources/chaiten-2008/west/README.md). Derived census screens and their graphic here are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Neither institution has endorsed this analysis.

## Coordinate replay across PROJ versions

The archived longitude and latitude columns preserve the original inverse projection. A change from pyproj 3.8.0 to 3.7.2 moved the inverse latitude of these nodes by up to 5.70 × 10⁻⁹ degrees, about 0.63 mm. Forward projection of the original coordinates recovered the sampling grid to within 0.08 µm on the second stack. The read-only check now tests the Euclidean distance to each projected node with a 1 µm tolerance. It still verifies the file hashes, site masks, ordering and numerical comparisons. A fresh byte-for-byte regeneration can differ on another stack.

The [coastal](../influence/receipt.json) and [lake](../../teo/influence/receipt.json) experiments recorded the entire file hash of this checker. Preserve both original recipes. For read-only verification, the [reviewed recipe pairs](../../../../../benchmarks/andes_chaiten_replay.py) bind each complete historic recipe at `d8269ed1cd7e040f26ad20ed678e6a4ab59ee0f0` to the exact corresponding reader. The only differences in the hashed files are this grid check and the calls to the compatibility check inside the two verification functions. Any new run still records the live file hashes and uses them to identify its own checkpoints. Verification of archived calculations is distinct from a byte-for-byte rerun with the historical code and dependencies.
