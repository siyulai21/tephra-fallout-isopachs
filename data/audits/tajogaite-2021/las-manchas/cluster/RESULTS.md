# Withholding the Las Manchas neighbourhood

[Design and disclosure](PROTOCOL.md) · [Distances and lineages](exposure.csv) · [All predictions](predictions.json) · [Scores](summary.csv) · [Changes by bed](paired.csv) · [Original section study](../RESULTS.md)

**The fitted spatial residual predicts part of the excess thickness even when all six tested beds and the four nearby early reports are withheld.** In that test the model still underestimated every bed. The six measurements were collectively 1.88 times the predicted medians for a repeat preserved bed, and 4.69 times the regional medians, using geometric means of the six ratios. At the 100 cm [Las Manchas section](../README.md) itself, the two predictions were 52.5 and 20.8 cm.

This is one deliberately selected cluster of thick, partly related deposits. The targets and the earlier site analysis were known before the [masks and scores were fixed](PROTOCOL.md). These results describe local transfer under the reference model. They neither calibrate a new method nor identify how much of the shared signal belongs in a volume.

## What the model predicted

Each pair gives the **regional / repeat preserved bed** median in cm. “Individual” keeps the other original sites except the target. LM is always absent. The main challenge withholds every observation within 500 m of LM. Withholding within 500 m of **any** test location gives an identical training table and is counted once. The wider exclusions are unions around all six locations.

| Target | Observed cm | Individual | 500 m group | 1.5 km group | 3 km group |
|---|---:|---:|---:|---:|---:|
| LM | 100 | 21.8 / 62.3 | 20.8 / 52.5 | 17.9 / 34.1 | 12.2 / 20.0 |
| LP35 | 182 | 23.4 / 64.9 | 22.8 / 58.6 | 19.6 / 38.2 | 13.0 / 21.9 |
| S004 | 80 | 19.1 / 50.7 | 18.4 / 45.0 | 15.9 / 29.5 | 11.1 / 17.7 |
| S415 | 58 | 19.6 / 52.9 | 18.7 / 45.8 | 16.3 / 30.3 | 11.3 / 18.2 |
| LP34 | 64 | 18.4 / 47.8 | 17.6 / 42.5 | 15.3 / 28.2 | 10.8 / 17.1 |
| S268 | 140 | 25.7 / 71.7 | 24.8 / 63.3 | 21.4 / 43.0 | 14.0 / 24.1 |

Under the first fit, with only LM absent, the repeat-bed medians at LP35, S004, S415, LP34 and S268 were 70.3, 52.1, 53.2, 48.7 and 75.4 cm. These five **in-sample** estimates are excluded from all scores. The [JSON record](predictions.json) stores them under `one-LM` together with the LM holdout. The other five individual fits each predict just one held-out target.

## Predictive performance

Each line uses the same six observations. Error is mean absolute log ratio to the corresponding median. Here all ratios exceed one, so the signed mean is identical. The log score is the mean natural log density evaluated **per unit of log thickness in cm** for a repeat bed, with higher values preferred. Counts refer to central repeat-bed prediction intervals.

| Exclusion | Nearest training site across targets, m | Regional error | Repeat error | Repeat log score | Mean CDF | Inside 50% | Inside 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Individual | 48–428 | 1.506 | 0.502 | −0.890 | 0.755 | 2 | 6 |
| **500 m group** | **508–906** | **1.545** | **0.632** | **−1.051** | **0.805** | **2** | **6** |
| 1.5 km group | 1547–1867 | 1.690 | 1.048 | −1.729 | 0.912 | 0 | 5 |
| 3 km group | 3006–3298 | 2.072 | 1.579 | −2.492 | 0.958 | 0 | 4 |

On the original scale, the geometric mean of measured thickness divided by the regional median rose from **4.51** under individual omission to **4.69**, **5.42** and **7.94** under the three group exclusions. The corresponding ratios for a repeat bed were **1.65**, **1.88**, **2.85** and **4.85**. A ratio of 1.88 means the typical observed depth by this measure was 88% greater than its forecast. It does not provide a multiplier for a mapped thickness field.

Relative to individual omissions, the common 500 m exclusion increased absolute repeat-bed error by 0.102–0.171 log units and reduced repeat-bed log score by 0.078–0.223 at **each** site. LM's central 95% interval still spanned 13.9–198.3 cm. Such intervals accommodate large misses. LP35 exceeded the 97.5th percentile at 1.5 km. LP35 and S268 exceeded it at 3 km. These six correlated targets cannot establish interval calibration.

[All four distributions](../RESULTS.md) are retained for every forecast, with medians, central intervals, log moments, CDF and density. The regional field is what enters the published map. Conditioning the correlated local residual adds a second spatial signal when predicting at a particular site. The repeat bed also includes independent scatter. For comparison, an artificial draw with **fresh independent** local and observation residuals keeps the regional log mean. At 500 m the mean absolute log error for the conditioned site was 0.632 and that for the independent experiment was 1.546. That contrast follows the difference in location of the distributions. Extra scatter alone barely changes their medians. Only the repeat bed is the model's predictive law for an observed thickness.

## What transfers, and what remains unresolved

All nine screened mixtures retained their spatial residual at the 3 km length. The 500 m exclusion removed four nearby Romero reports, including R13 only 48 m from LM, and the other five measured beds. More distant training still raised the median prediction by a factor of 2.49 relative to the regional field across these six targets. Even the 3 km screen left a factor of 1.64. The covariance still permits considerable correlation at one length.

The 3 km challenge forces **inward extrapolation for every target**. Their WGS84 distances from the adopted vent range from 1.18 to 1.80 km. The closest remaining training site, S218, lies 1.847 km from it. The slightly different minimum radius 1.84649 km in [design.json](design.json) uses the model's scaled equal-area coordinates. The 3 km screen also removes 16 of 20 early minima. Changes between these tests combine separation, radial extrapolation, changing source mix and changing fitted parameters.

A shared excess can arise from actual deposition, terrain redistribution, near-vent ballistics, common preservation or measurement practice, or limitations of the point origin and regional shape. Source overlap remains outside the buffer. The [individual exposure histories](PROTOCOL.md#source-relationships) include possible road effects at LM, mapped-log ambiguities at the LP stations and later ground observations at the Shatto stations. Nearby layers can share preservation or exposure. There is no independent estimate of the original mass deposited at these locations. This experiment leaves the mapped field and its integral unchanged.

A test that could inform **volume** would need colocated immediate, independently measured primary deposits and later profiles with known substrate, exposure time, rain and reworking history. Hold out entire groups and campaign lineages, retain control coverage at comparable vent radii, and score prediction of the immediate measurements separately from preservation. A quantity in mass per area would require matched bulk-density evidence before comparison with integrated thickness. This six-site result supplies a distance and scale challenge for such work, without assigning any prespecified fraction of the residual to fallout.

## Numerical and identity checks

The [driver](../../../../../benchmarks/tajogaite_las_manchas_cluster_fit.py) recreated the control posterior byte for byte and reproduced the earlier LM diagnostic. Each distinct fit recomputed support from its training rows, retained at least 0.99999 of screened weight, and passed the numerical criteria. Direct Gaussian conditioning and ordinary marginal routines agreed within 1.1 × 10⁻¹² on the stored component checks. The [tests](../../../../../tests/test_tajogaite_las_manchas_cluster_fit.py) reconstruct scores from geographic membership, the observed thicknesses and the mixture quantiles. A separate review checked WGS84 training membership for each of the 24 held-out predictions against all 283 records and independently confirmed all 16 mean log ratios. All 29 predictions, including five training comparisons, are accounted for. No field integration was run.

To verify the compact results on an ordinary checkout run

```sh
.venv/bin/python -m benchmarks.tajogaite_las_manchas_cluster_fit \
  --verify data/audits/tajogaite-2021/las-manchas/cluster
.venv/bin/python -m pytest -q tests/test_tajogaite_las_manchas_cluster*.py
```

For numerical replay use the [tested stack](../../../../../requirements-tested.txt) and the following commands from the repository root in Bash. The two Git objects must be available. The study snapshot includes the protocol and the earlier section results, and the separate engine snapshot supplies the historical model.

```bash
set -euo pipefail
repo="$PWD"
work="$(mktemp -d)"
mkdir "$work/engine" "$work/study"
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab \
  'src/*.py' 'src/empirical_isopach/assets/wrapped-source-areas.json' \
  'src/empirical_isopach/assets/relief/*.json' | tar -x -C "$work/engine"
git archive f80dfb2392f5dc66e4c0e635b331f4ce8dd785a0 \
  benchmarks data/audits/tajogaite-2021/las-manchas \
  data/audits/tajogaite-2021/localities.csv \
  data/inputs/tajogaite-2021-field-surveys-{fitting,reported}.csv \
  data/sources/tajogaite-2021/{emsr546-areas.zip,la-palma-ign-2026.geojson.gz} \
  eruptions/tajogaite-2021/results/wrapped-angular-covariance/{posterior.npz,earth-integrals.json,report.json} \
  | tar -x -C "$work/study"
cp benchmarks/tajogaite_las_manchas_cluster_fit.py "$work/study/benchmarks/"
cd "$work/engine"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH="$work/study"
"$repo/.venv/bin/python" -m benchmarks.tajogaite_las_manchas_cluster_fit \
  --output "$work/out" --resume
for name in predictions.json summary.csv paired.csv; do
  cmp "$work/out/$name" "$repo/data/audits/tajogaite-2021/las-manchas/cluster/$name"
done
```

Keep `$work` with the posterior packets, training receipts and predictions for review or resumption. The driver checks completed receipts. It stops for inspection if a partial set is encountered. On a different numerical stack investigate any byte mismatches before drawing comparisons.
