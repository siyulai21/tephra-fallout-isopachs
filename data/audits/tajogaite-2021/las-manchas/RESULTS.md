# Las Manchas and a large local thickness residual

[Field evidence](README.md) · [Frozen protocol](PROTOCOL.md) · [Registered comparison](wrapped-comparison.json) · [Later diagnostic](posthoc.json)

The published 282-site regional field predicted **21.76 cm** at the [100 cm LP-212 section](section.csv), about 22% of the reported thickness. The same fit predicted **62.33 cm for a preserved bed** at the site once information from nearby local residuals was included. Adding the measured section raised the regional median by **0.70%** to 21.92 cm and raised the repeat-bed median to 64.23 cm. The one-sided alternative and excluding the nearby October record R13 both left the regional median near 22 cm. The discrepancy extends to neighbouring points.

The [source review](README.md) favours the authors' reported 100 cm as the thickness of an interpreted event sequence on 17 January 2022. The exact base, rounding, site representativeness and preservation remain uncertain. The prior survey, nearby residuals and this section's reported depth informed the design. These are **descriptive comparisons**, separate from the catalogue. This exercise leaves the published field unchanged.

## Registered contrasts

All entries are in cm. The regional field excludes additional scatter associated with a preserved bed. The 25th and 75th percentiles in this table therefore cannot be used to assess coverage of observed beds.

| Treatment | Rows | LM 25th | LM median | LM 75th |
|---|---:|---:|---:|---:|
| Omit LM, original field | 282 | 15.51 | 21.76 | 30.54 |
| Include section as 100 cm | 283 | 15.62 | 21.92 | 30.74 |
| Include LM as ≥100 cm event | 283 | 15.71 | 22.04 | 30.91 |
| Include section and exclude R13 | 282 | 15.60 | 21.89 | 30.71 |

The bound likelihood is a special treatment of LM alone, outside the catalogue minimum policy. The 20 previous early minima retained their point likelihoods until R13 was removed in the last contrast. Exclusion of R13 tests possible local dependence, without identifying the two sections as one exposure.

### All 13 fixed probes

Distances are from LM. [Prior records](neighbours.csv) distinguish five accepted totals, four earlier minima and three locations without a quantified total. A dash retains the unmeasured status. Each prediction column is a **regional median** in cm. Only the omit column excludes LM, while the last column excludes R13. Other observations here enter all four fits.

| Site | Distance (m) | Reported cm | Omit | Section | Bound | Section without R13 |
|---|---:|---:|---:|---:|---:|---:|
| LM | 0 | 100 | 21.76 | 21.92 | 22.04 | 21.89 |
| R13 | 48.03 | ≥70 | 21.85 | 22.00 | 22.13 | 21.97 |
| LP67 | 110.04 | — | 20.99 | 21.14 | 21.26 | 21.11 |
| LP39 | 119.03 | — | 22.40 | 22.56 | 22.69 | 22.53 |
| LP64 | 171.27 | — | 23.03 | 23.19 | 23.33 | 23.16 |
| LP35 | 223.57 | 182 | 23.89 | 24.07 | 24.21 | 24.03 |
| S004 | 249.72 | 80 | 19.21 | 19.34 | 19.45 | 19.31 |
| S415 | 262.90 | 58 | 19.61 | 19.75 | 19.86 | 19.72 |
| R18 | 291.36 | ≥42 | 18.94 | 19.07 | 19.18 | 19.05 |
| R14 | 299.16 | ≥31 | 18.34 | 18.47 | 18.57 | 18.45 |
| LP34 | 350.05 | 64 | 18.43 | 18.55 | 18.65 | 18.53 |
| R12 | 394.57 | ≥27 | 17.20 | 17.32 | 17.41 | 17.29 |
| S268 | 449.71 | 140 | 26.08 | 26.26 | 26.41 | 26.23 |

All five nearby totals and all four early minima exceed the corresponding regional median in every treatment. They sample a narrow area around the same cone. Spatial dependence, different collection times and the selection of this neighbourhood preclude treating these signs as independent evidence. The largest absolute natural-log change among the 13 fixed probes occurred at LP35 for each contrast. The signed changes were +0.00714 for adding the section, +0.00587 for using the bound instead of the measurement and −0.00135 for dropping R13 while keeping the measured section.

### Integrated pointwise maps

Units are **million m³**. Multiply the machine record's km³ by 1,000. The three columns integrate the three pointwise depth percentiles over the Earth. They do not form a volume interval. Each radial column partitions the integral of the median map using the reference engine's equal-area radial coordinate in km, with the lower edge included.

| Treatment | 25th | Median | 75th | <3 | 3–30 | 30–300 | ≥300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Omit | 40.333 | 140.546 | 763.189 | 3.978 | 22.974 | 106.848 | 6.745 |
| Section | 40.489 | 141.088 | 766.030 | 3.997 | 23.000 | 107.299 | 6.792 |
| Bound | 40.452 | 141.015 | 766.235 | 4.012 | 23.014 | 107.257 | 6.732 |
| Section without R13 | 40.463 | 140.998 | 765.557 | 3.993 | 22.995 | 107.225 | 6.784 |

Adding the section increased the median-map integral by 0.541 million m³ (+0.39%). The contribution below 3 km was +0.019 million m³. **About 83% of the change** arose at 30–300 km, beyond the outermost fitting radius of 21.00 km. This is a change to extrapolation, without marine observations to verify it. Replacing the measured LM likelihood by a bound raised the LM median but lowered the Earth integral by 0.073 million m³. Excluding R13 reduced it by 0.089 million m³. No island footprint, integrated mass or new volume confidence interval was calculated.

Both quadrature rules passed in all cases, with largest relative refinement 0.00000224 across the 12 integrated maps. Retained screening mass exceeded 0.99999. The recorded maximum expectation propagation residual was zero. In the one-event scenario the minimum relative effective sample size was 0.99999865 and the log-evidence scramble range 0.00000541. Those checks concern the numerical calculations. The field interpretation and the large extrapolation remain open.


## Post hoc check of the unexpectedly small response

This investigation began **after** the four comparisons had passed. It uses only `omit` and `section`, without changing observations, priors, fitting settings or quadrature. It addresses whether the observed depth entered the training data, which thickness the maps represent and how much of the discrepancy the likelihood assigns to local scatter.

Write the model of an observed log depth in cm as `y = m + f + u + ε`. The reported regional map uses the transported mean `m` plus regional deviation `f`. The local spatial effect `u` has its own covariance and `ε` is independent observation scatter. Neither residual is uniquely identified with a physical process. In particular the model cannot tell whether a shared excess is a genuine local fallout lobe, ballistic material, remobilisation or a survey effect.

**The local residual is absent from the published map and its integral.** The observation-prediction code can estimate that residual at other locations using correlation with the training records. The mapping code instead keeps the regional field, including its coherent realisations, without adding the residual surface. The residual covariance still influences the fitted regional model through the likelihood. In the [reference engine](PROTOCOL.md#numerical-controls), compare `Posterior.distribution(noise=True)` in `regional.py` with `RegionalField.from_fit` and `CoherentFields` in `field.py` and `integrate` in `integrate.py`.

The [diagnostic](../../../../benchmarks/tajogaite_las_manchas_residual.py) repeats each fit with the LM row passed to the normal scoring routine, once absent from training and once present. A direct Gaussian solve separately reconstructs component means and variances, using the same basis, fitted mixture weights and continuation. With training covariance `K` including the independent diagonal and numerical jitter, use `w = K⁻¹ k`, posterior mean `m* + wᵀ(y − m)` and variance `v* − kᵀ w` for a target covariance column `k` and prior variance `v*`. The Matérn correlation is reconstructed from spherical chord lengths independently of the prediction code.

1. **Regional field** uses the cross-covariance of `f` alone.
2. **Site effect included** uses the cross-covariance of `f + u`. This is a latent log depth conditional on the spatial residual.
3. **Repeat bed at this site** retains that residual and adds fresh independent observation variance. This is the engine's preserved-bed prediction, with no extra reported log standard deviation. The omission gives a prediction without the LM response. The section result reuses the observation and has no out-of-sample interpretation.
4. **Independent residual experiment** adds the full, unconditioned variance of `u + ε` to the regional posterior. It asks what dispersion would follow if a new observation retained no shared local residual. This hypothetical replicate differs from the model's usual spatial prediction at this coordinate.


### Training and likelihood checks

The comparison used the ordinary regional fit, with no separate source-excess component. The newly appended point is line **284** including the header. Its canonical zero-based index is **72**, with log value `ln(100)`, no censoring and no extra reported measurement variance. Projected coordinates are (−1.314116, −0.670223) km, which round-trip to the published position within 1 cm. Removing this one row restored every previous value, position, flag and row ID in canonical order. Both repeated fits produced the original posterior packet SHA-256 hashes exactly. At LM the conditional means and variances from the direct solve and the fitting code differed by less than 7 × 10⁻¹³ across all retained components of the regional and preserved-bed predictions.

| Prediction at LM | Training includes LM | Median (cm) | 2.5–97.5% (cm) | Probability ≥100 cm |
|---|:---:|---:|---:|---:|
| Regional | No | 21.76 | 8.11–58.14 | 0.00117 |
| Site effect included | No | 62.33 | 45.06–86.22 | 0.00215 |
| Repeat bed | No | 62.33 | 17.18–226.16 | 0.23610 |
| Independent residual experiment | No | 21.76 | 2.88–163.96 | 0.06943 |
| Regional | Yes | 21.92 | 8.18–58.50 | 0.00122 |
| Site effect included | Yes | 64.23 | 46.92–87.92 | 0.00286 |
| Repeat bed | Yes | 64.23 | 17.75–232.44 | 0.24994 |
| Independent residual experiment | Yes | 21.91 | 2.90–165.06 | 0.07031 |

Before inclusion, the log difference between 100 cm and the regional **geometric mean** was 1.5254. Of this, 1.0527 was already predicted by the correlated local effect. The remaining 0.4727 was 0.719 standard deviations of the repeat-bed predictive mixture, whose log density at `ln(100)` was −0.758 per natural-log unit (log of the density in log cm). The site effect was informed by neighbouring observations, including the early 70 cm value. The 100 cm reading is unusual under the primary-field marginal and plausible under the much wider observation model. The analogous in-sample decomposition was 1.5184 = 1.0756 + 0.4428, with a repeat-bed log density of −0.725.

Every retained covariance component in both mixtures used the **3 km** residual scale, with half the preconditioning residual variance assigned to that spatial effect. This describes the surviving mixture under these model choices, after numerical screening. It does not establish a physical correlation length or identify a preservation mechanism.

**A derivative holding mixture weights fixed answers a narrower question.** In the section fit, perturb only the log datum at LM and freeze all retained components, weights and support. The derivative of regional mean log depth is 0.0154. The derivative of the local effect is 0.0479, leaving 0.9367 for the independent residual including numerical jitter. The three sensitivities sum to one. They do not allocate percentages of observed thickness, the original discrepancy, a physical volume or an actual refit. The complete refit is quantified by the registered contrasts above.

**Scientific implication.** Agreement with a preserved-bed observation can coexist with a much thinner inferred primary field. Model skill at predicting a repeat bed is insufficient to establish that the regional field used for volume includes all local primary deposition. This comparison cannot determine how much of the spatial effect belongs in an integrated fallout field. A useful further test would separate clustered primary deposition from site preservation with independent source observations, spatially blocked predictions and synthetic deposits whose primary volume is known.

## Reproduction

The [registered driver](../../../../benchmarks/tajogaite_las_manchas_fit.py) checks signed field inputs, numerical rules and published controls. The [later diagnostic](../../../../benchmarks/tajogaite_las_manchas_residual.py) requires the completed comparison. For fast verification in a checkout containing this supplement, run the following from the repository root.

```sh
.venv/bin/python -m benchmarks.tajogaite_las_manchas_fit --verify \
  data/audits/tajogaite-2021/las-manchas/wrapped-comparison.json
.venv/bin/python -m pytest -q tests/test_tajogaite_las_manchas*.py
```

For numerical replay use the project's [tested software stack](../../../../requirements-tested.txt), one thread, and a separate copy of the original engine. The procedure below uses the registered source revision `16837b97564e4d2812cf8da50d7b93351bf7a0fd` and the engine revision in the [protocol](PROTOCOL.md). Both Git objects must be present. It leaves the checkout untouched. The source snapshot contains the original 282-site control. Run in Bash from the repository root with this supplement available.

```bash
set -euo pipefail
repo="$PWD"
work="$(mktemp -d)"
mkdir "$work/engine" "$work/study"
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab \
  'src/*.py' 'src/empirical_isopach/assets/wrapped-source-areas.json' \
  'src/empirical_isopach/assets/relief/*.json' | tar -x -C "$work/engine"
git archive 16837b97564e4d2812cf8da50d7b93351bf7a0fd \
  benchmarks data/audits/tajogaite-2021/las-manchas \
  data/audits/tajogaite-2021/localities.csv \
  data/inputs/tajogaite-2021-field-surveys-{fitting,reported}.csv \
  data/sources/tajogaite-2021/{emsr546-areas.zip,la-palma-ign-2026.geojson.gz} \
  eruptions/tajogaite-2021/results/wrapped-angular-covariance/{posterior.npz,earth-integrals.json,report.json} \
  | tar -x -C "$work/study"
cp benchmarks/tajogaite_las_manchas_{fit,residual}.py "$work/study/benchmarks/"
cd "$work/engine"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH="$work/study"
"$repo/.venv/bin/python" -m benchmarks.tajogaite_las_manchas_fit \
  --output "$work/out" --resume
"$repo/.venv/bin/python" -m benchmarks.tajogaite_las_manchas_residual \
  --comparison "$work/out/wrapped-comparison.json" --output "$work/out/posthoc.json"
for name in wrapped-comparison.json posthoc.json; do
  cmp "$work/out/$name" "$repo/data/audits/tajogaite-2021/las-manchas/$name"
done
```

Keep `$work` for the separate receipts, posterior packets and integrals. After interruption, reuse the same directories, check the reported hashes and repeat the two model commands there. Exact binary comparison is intentionally strict. On different mathematical libraries or hardware investigate discrepancies before interpreting them. Never overwrite a signed control with a new fit.
