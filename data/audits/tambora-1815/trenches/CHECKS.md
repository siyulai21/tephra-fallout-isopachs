# Testing the attribution and its effect on a fit

[Interpretation](README.md) · [Field sources](EVIDENCE.md) · [Main design](PLAN.md) · [Marginal test](MINIMA.md) · [Joint test](JOINT.md)

## Shared contacts

For any run of n adjacent beds the Gully thickness uses exactly two depths. The square uses n direct thicknesses. If every printed value can move by at most r cm, any difference d requires |d| ≤ (2 + n)r. The [six intervals](contacts.csv) include both ash beds, the middle pumice, both adjacent pairs and the full sequence. The ash differences force r ≥ 1 cm, twice the ordinary rounding allowance. At r = 1 a simultaneous witness exists. In cm, the Gully depths 226, 221, 205, 202 can move to 225, 222, 206, 201. The resulting beds are 3, 16, 5. Each falls within 1 cm of 2, 16, 6. These are hypothetical perturbations only.

## One candidate at a time

The [design at 7b2d9f11](https://github.com/siyulai21/tephra-fallout-isopachs/commit/7b2d9f1138f8c2b504166399365a9d91acd52f4c) precedes the 22 fits. The two background controls are [factorial-00 and factorial-15](../legacy/PLAN.md). The first has all 26 supplied points. The second uses the two printed coordinate substitutions and omits Ternate, three distal proxies, the Foot of Tambora and Batavia, leaving 20. These are deliberately imperfect controls. Both ignore lines 28–29.

We recomputed each control. Every addition uses one study key (30) and a reported-minimum flag. The numeric likelihood uses the [repository point convention](../../../../docs/methods/reported-minimum-fitting.md). The p. 82 site coordinate rounded to hundredths of a degree represents the northwest vicinity. The exact wall coordinates remain unknown. Using the same proxy holds position fixed across interpretations. The four 1 km shifts test sensitivity within the vicinity. They do not cover a wrongly identified settlement.

The [fits](fits.csv) record numeric fingerprints, projected coordinates, natural log cm, integration rules, weights and diagnostics. The [36 paired comparisons](contrasts.csv) use 100 × (case / reference − 1). Each inclusion compares with omission on its own background. Scope and displacement compare with the main reading for the same section at the centre. All posterior checks passed. The largest relative change between 72 and 144 bearings was below 0.00000027. No sign or 10% decision changed between the two rules.

* All **20** point additions lower the vent median (11.14–42.58%). Their whole-Earth integrals of pointwise medians fall only 0.41–3.03%. None of these is an integrated posterior uncertainty interval.
* Of **eight** scope contrasts, retaining only E at T7S1 changes the vent by over 10% on both backgrounds (−11.11%, −15.28%). All other absolute changes are below 6%. Each of **eight** position contrasts changes the vent by less than 0.91% and the integral by less than 0.016%.
* A further check suggested during review splits the reduced survey at its last radius, 530.105 km. Relative to omission, Gully 39 cm loses 1.262 km³ inside and gains 0.589 km³ outside. T7S1 24 cm loses 2.442 km³ inside and gains 0.933 km³ outside. Extrapolation offsets about 47% and 38% of the respective interior losses. The supplied survey extends to 1,802.448 km, so its outside region differs.

## Why the vent changed

The 22 profiles prompted two subsequent diagnostics. Both use the same six central thresholds on both backgrounds. Neither changes model settings in the release. No airborne phase proportions are inferred.

**Location first.** Withhold the candidate depth and use all the geometry of the augmented survey, including upwind variances. Fit only the original points. The nearest radius stays at 15.566 km on the supplied background and falls from 35.006 to 18.736 km on the reduced background. The corresponding vent medians change by −0.006% and +4.019% from omission. Geometry alone cannot explain the decreases.

**Probability bounds.** With this geometry fixed, let V be latent vent thickness and Y the preserved thickness one could observe at the proxy. For threshold L, calculate p = P(Y ≥ L) before observing any new thickness. If the only new information is that event, a conditional median must leave at least p/2 of the original V probability on each side. The [marginal check](minima.csv) at design `2c1170e4e51e19e27267447a7cfa5172fba55189` excludes ten point-fit medians. Positive `outside_by` is the distance in probability beyond the feasible rank interval. Reduced 39 cm and 44 cm remain unresolved on this test. At 39 cm, for example, p = 0.718 and the possible interval is 50.02–79.67 cm. The point fit gives 50.90 cm.

**Joint prediction.** The [second follow-up](https://github.com/siyulai21/tephra-fallout-isopachs/commit/c008cf4977d819556c80873b92333d24d1221ac5) uses the model's actual joint law. In each retained Gaussian component condition log V and log Y on the background. The vent has the regional field alone. Y and the training beds also share a local preservation process. Subtract the covariance mediated by training data using the same Cholesky factor as the fit. If x and y denote the component-standardized log vent candidate and log threshold and ρ their conditional correlation, the numerator is the weighted sum of Φ₂(x, −y, −ρ). Divide by the weighted sum of Φ(−y). Solve for a ratio of one half. Weight before dividing, since the event also changes mixture weights.

The [joint medians](joint.csv) rise **1.13–21.10%** relative to location alone, while fitting each threshold at face value lowers the vent **14.57–44.80%**. All three reduced Gully cases exceed +10% under the event assumption. The two previously unresolved medians are 74.00 and 76.27 cm. The correlation integral at orders 32 and 64 agrees to better than 1e-12 in probability. Conditioning instead at the exact log threshold by Gaussian regression and density weighting within each retained mixture reproduces every separate point refit within 0.0009%. These percentages have a different denominator from the inclusion contrasts.

A selected partial section can convey timing, component identity, sampling choice and preservation in addition to a minimum. Treating it as a threshold alone is a contrasting reporting assumption. Neither the sign reversal nor the small integral changes establish a preferred reporting law. We computed event-conditioned **vent** medians only. No event-conditioned volume follows from them.

## Review record

17 December 2026 UTC. The five first readers received the [guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `40b86145e3329dd706da507480a4b8ccec813694` (SHA-256 `632f559bdd1ef2742766bd417ffda3ee5fd9bdcdb225969c4129370bea712a0c`), their target question, one verified source and no earlier findings or answers. They knew the named target. The guide, task instructions and access conditions were visible. Each saved a private answer before comparison. One CPU each, stopping on completion, mismatch or budget. Keep native units and printed labels. Require explicit local measurements, test rival locations, deposits and timing, preserve conflicts, extract no values from image geometry. For exact values check equality at printed precision and separately consider stated rounding. The following summaries and SHA-256 digests identify the private first accounts. They need the retained workspace and permission to recover in full.

| Allowed source and assignment | Limits in minutes and MiB | First finding and digest |
|---|---|---|
| A, read the Gully stations, fall units and contacts | 7, 40 | 5, 16, 3, 20 cm at one section. Depth to soil from the gully floor can be mistaken for the pumice sum. `7484a49ff17275c64c26aaadfebd5d18ec94772759e999e91b73c3d18dde128a` |
| B, ch. 5 alone, test single-square attribution and alternatives | 7, 45 | 24 cm provisionally, 22 without basal F. Ponding could inflate the local sum. `df882542edfc6f38e269fe332b5b24fa1a475f79c4d410495ed6860437d0c02e` |
| B, whole book, recover spatial and campaign ties using explicit references or unique geometry | 8, 40 | No unique square tie. The pit vector is predominantly south under ordinary rounding. Approximate spherical distance 26.4 m. `22295ec993fafb020b58050520820bec2a3e53651e39282ded73034a634e9bc5` |
| C, seek named local fallout measurements and survey ties | 6, 35 | Village order and interruption of F-4. No numbered trench contact depths. `7581892c8d0438499b9d548e0359402ca70e94e9f1d548e1ec3c0f3ecfa4d9b9` |
| E, pp. 125–134 alone, test grid transfer to T7S1 and search other squares | 5, 30 | Two offsets yield a 5 m pitch and a conditional 30 m offset. No T7S1 fix. `9fd899177d42f8934fb04c2f216aa0199b47340028d5cd0c1f28ca8d9987ef73` |

The director checked printed contacts, labels, map relationships and the cited articles, computed the ellipsoidal displacement and reconciled timing. B supplies overlapping evidence to two readers. E supplies a conditional indexing rule missing from B. A and C share investigators. None of these comparisons constitutes new field replication.

Two **informed** critiques used the working code, tables, designs and public inputs without private sources. One CPU each. The first (7 minutes, 30 MiB, SHA-256 `a240188847908ddc8aebd0132d26f003e81ad69d3c63d0d340fcf81cafeb9ec3`) checked all fingerprints, paired effects and rounding including the witness. We confirmed the outside-radius offset and pinned absolute outputs as well as ratios.

The second (6 minutes, 50 MiB, SHA-256 `4e94b56cc9fb848ea9b447e907dcf43e5b4bda7cfc727657868188070911e163`) rebuilt the full covariance with the same basis and transport, used Owen's T and separately integrated conditional normal probabilities over the tail. All 12 event medians agreed within 1e-10 cm. Removing posterior screening changed the conditional CDF at those medians by at most 0.000024 and preserved every sign and 10% decision. We added the suggested comparison of current centre fingerprints with the archived inputs and repeated both checks. These critique scripts are private working files. The public replay uses the correlation integral.

## Replay

The first three commands use public files and no network. They check stored model identities and derived quantities without refitting. For the last two use the [tested environment](../../../../requirements-tested.txt) on this study revision, with single-thread numerical libraries. They rebuild the posterior diagnostics and compare with saved tables. Use the study revision if a later engine or numerical stack changes a fingerprint.

```sh
python -m benchmarks.verify_sources --case tambora
python -m benchmarks.tambora_trench_figure
python -m pytest -q tests/test_tambora_trenches.py
python -m benchmarks.wrapped_angular.tambora_minima
python -m benchmarks.wrapped_angular.tambora_minima --joint
```

To regenerate the 22 point profiles, choose a fresh private output directory. The [driver](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_trenches.py) reuses each matching completed calculation on interruption. The combined file is written only once. Compare the evidence columns exactly, numeric outputs to rounding and every decision with the [published fits](fits.csv).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m benchmarks.wrapped_angular.tambora_trenches --output "$out" --workers 3
```

The 22 fits used 248 seconds elapsed and 649 CPU seconds on this machine. The two posterior checks took about 5 and 7 seconds in the first runs. See the [source comparison](../../../../benchmarks/tambora_trenches.py) for portable reconstruction of the likelihood fingerprints from published doubles, the [marginal code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_minima.py) and the [joint calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_joint.py).
