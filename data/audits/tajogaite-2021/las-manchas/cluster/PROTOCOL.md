# Can the local residual predict a group of nearby beds?

[Source record](../README.md) · [Earlier sensitivity and exploratory result](../RESULTS.md) · [Targets and masks](masks.csv) · [Source exposure](exposure.csv) · [Design hashes](design.json)

## Scope and timing

The 100 cm Las Manchas (LM) section received a much smaller regional prediction than the bed prediction conditional on a correlated residual. A new question follows. **If all the measured beds in this small patch are unseen, does the model still predict their thickness?** The principal challenge is a common geographic omission. Separate less stringent and wider exclusions test the dependence of the answer on training distance.

This is a **descriptive** check of one previously inspected patch on one island. The original 282-site fit, related survey holdouts, the section sensitivity and the post hoc LM diagnostic have been examined. All six thicknesses and their regional predictions under the earlier section scenarios were known. They cannot be a sealed prospective test. This design fixes the new masks and scoring outcomes before calculating their predictions. Study selection, location and choice of distances use earlier evidence. No outcomes here select a model setting or change the catalogue.

## Targets and geography

Use all six reported positive totals within 500 m of LM, including LM. Preserve the five earlier totals even though the outcrops and surface measurements do not share a collection protocol. Exclude the four early Romero minima from all targets. Retain their published point coding when in training. Each distance is the WGS84 inverse geodesic at the recorded coordinates. Test exclusions before rounding. Do not snap to a road, a neighbouring dot or a common locality. All exclusions use `≤` at the boundary. The source design and every training and target CSV are bound in [design.json](design.json), SHA-256 `ec4248563713f8859f76e6fa67f10067a3b98458e2bea8f9842826c36e9aa3e9`.

| Target | Recorded cm | From LM (m) | Nearest other fitted location on individual omission, distance (m) | Nearest after common 500 m omission (m) |
|---|---:|---:|---|---:|
| LM | 100 | 0 | R13, 48 | 789 |
| LP35 | 182 | 224 | R13, 190 | 906 |
| S004 | 80 | 250 | R18, 48 | 567 |
| S415 | 58 | 263 | R18, 67 | 611 |
| LP34 | 64 | 350 | R18, 59 | 508 |
| S268 | 140 | 450 | LP35, 428 | 579 |

**LM never enters training.** All other groups are subsets of the original 282-site edition, using the [published fitting values](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tajogaite-2021-field-surveys-fitting.csv) in unchanged order. The design uses six individually omitted targets and three distinct common training sets. The union of the six 500 m disks removes exactly the same training points as the 500 m LM disk. Keep the two definitions in the mask ledger, reuse the fit and count the result once. After detecting this identity and the lack of any training site as close to the vent as the targets under the 3 km screen, add the intermediate **1.5 km** challenge. This decision preceded all predictions for the new masks.

| Design | Exclusion | Training records | Prior minima fitted as points | Use |
|---|---|---:|---:|---|
| `one-LM` | LM | 282 | 20 | Evaluate LM as the individual control. Predict the other five as **in-sample** comparisons only. |
| Five `one-<ID>` fits | LM and the target | 281 each | 20 | One separately omitted prior total per fit. The five other training sets differ and are strongly dependent. |
| **`lm-500m`** | All records within 500 m of LM | **273** | **16** | Main test, all six totals held out together. Removes R13, R18, R14 and R12 too. |
| `union-500m` | Within 500 m of any target | 273 | 16 | Identical control on minimum separation, no new fit. |
| `union-1500m` | Within 1.5 km of any target | 249 | 14 | Half the previously seen 3 km scale. |
| `union-3000m` | Within 3 km of any target | 167 | 4 | One 3 km scale. Includes inward extrapolation. |

[Exposure](exposure.csv) gives all 60 target by design combinations including unscored ones, the target's training status, and other retained records overall and by publication family. For each group report count, nearest other ID and its distance. An empty distance means the family is absent. The nearest stations at the 500 m, 1.5 km and 3 km union cutoffs are about 7.8, 36.2 and 6.3 m from the respective decision boundaries. Unknown GPS errors could affect membership. [Independent tests](../../../../../tests/test_tajogaite_las_manchas_cluster.py) repeat the mask decisions with three-dimensional straight chords. These distances are only a check on the exclusions.

The widest omission forces prediction inside the unsampled central disk. Training starts about 1.846 km from the vent, beyond all six targets at roughly 1.18–1.80 km. The other exclusions start at radii of 0.34–0.60 km. Wider tests change proximal coverage, source mixture, support, and the number of minima as well as separation. In a Matérn 3/2 correlation model a distance equal to its length still gives about 0.48 correlation. A 3 km exclusion does not ensure independence.

## Source relationships

- [Dayton](../README.md), 17 January 2022, is a single reported total across two papers. The road setting, buried base and effective precision remain uncertain. The cited eruptive chronology shares evidence with Romero. No other Dayton thickness enters training.
- [Bonadonna](../../FIGURES.md) LP34 and LP35 share a mapped-log survey with positions from a later specimen workbook. Preserve LP35 once despite later replication in the literature. LP34/65 and LP35/64 have close map labels. Site-specific visit dates, surface preservation and possible upper reworking are unresolved. A common origin was estimated using specimen **distances**, including LP locality information. That origin is held fixed, so independence does not extend to geographic design.
- [Shatto](../../README.md#shatto-field-series) S004, S415 and S268 share the inferred ground group from the spring 2022 field series. S004 and S415 are 79.5 m apart. LP34 is 104.7 and 107.2 m away from them respectively. Different IDs do not guarantee independent beds or preservation errors. The field-versus-imagery split is inferred. No raster-derived heights, graphical LP5 total, plant plots or unquantified exposure become extra observations.
- [Romero](../../ROMERO.md) R13 and R18 are nearest to five of the six individual targets under their individual masks. These October observations are earlier, partial and retained only at their printed minimum in the fitting edition. Retention through the full eruption and relative exposure heights are uncertain. All the 500 m grouping tests remove the nearby four minima.
- [Position checks](../../POSITION.md) place LP35 about 11 m outside the final mapped flow. S268 and LM lie within 1.5 km of the adopted point origin, as does LP35. The migrating source and possible near-vent ballistic material affect interpretation. Current buildings and lava margins are geometric screens, not substrate observations.

The common 500 m test retains 250 Shatto, seven Bonadonna and 16 Romero records, while the 3 km test retains 158, five and four. All retain some source lineage for the earlier targets. Removing Shatto completely would leave at most 29 earlier inputs, 20 of them partial. The present test addresses spatial leakage and documents shared sources without equating a source purge to a distance test.

## Fit, scoring and failure policy

1. Use reference engine `8d94fc059fb97d7c1b5330801848731edc29dcab` and the [original settings](../PROTOCOL.md). All nine unique fits must have the stated effective local-direction continuation and wrapped regional covariance, with no additional source excess. Recompute support and posterior weights separately on each training set. Never compute the continuation from test points. Save numerical checks and packet digests per unique fit with exact training CSV and target identities. Require the control to regenerate the published posterior packet and match the earlier LM diagnostic. Stop on identity, projection or numerical failure. Preserve failed receipts, and report missing forecasts if unresolved.
2. Report every target prediction for the six individual holdouts, all three distinct common tests, and the five older in-sample comparisons. Retain individual results even for numerically extreme misses. Keep scores for all in-sample comparisons separate. Do not refit the repeated `union-500m` mask. Do not integrate any field or tune covariance.
3. Use the four definitions from the [post hoc decomposition](../RESULTS.md). Calculate regional, regional plus conditioned site effect, repeat preserved bed, and the experiment with fresh independent local and observation scatter. Report all four medians, central 50% and 95% intervals and log-residual diagnostics per target. Check the regional and repeat-bed laws against the ordinary scoring code. Explicitly record posterior mass by spatial residual length. Keep a native likelihood score per **log cm** for the repeat bed. A different observed unit convention changes density, so hold the transformation fixed.
4. For the six held-out predictions in each distinct design, average the absolute natural log of observed over median for each definition, and the signed log ratio. Also report median absolute log error, repeat-bed mean log density, CDF and central 50% and 95% coverage counts. The conditional site and regional quantities are latent. Their residuals against measured depths diagnose a mismatch of physical targets. They cannot establish observational calibration. Show the target-by-target change in repeat log score and absolute error under grouping, with the primary comparison `lm-500m` against individual omissions. Wider tests are stress checks. Weight targets equally. Do not pool correlated replicates or perform a significance test on six sites.
5. Predictive support for a coherent local residual would require spatial transfer into unseen beds after neighbourhood exclusion. If it transfers, preservation, field-team and substrate effects could still explain the common residual. If it fails, the relative roles of support, changing survey mix and origin uncertainty remain unresolved. No outcome here identifies the part of the observed dispersion that belongs in an integrated volume. An independent physical test with known primary deposition or matched observations of subsequent preservation is still needed.

## Rebuild the design

From the repository root run the following commands. Supplying `--export` also saves every fitting table and the common six-row target CSV. The check itself needs no fitted packet.

```sh
.venv/bin/python -m benchmarks.tajogaite_las_manchas_cluster --export results/lm-design
.venv/bin/python -m pytest -q tests/test_tajogaite_las_manchas_cluster.py
```

The [driver](../../../../../benchmarks/tajogaite_las_manchas_cluster.py) verifies all masks, distance and lineage entries, and source digests. Add `--write` only to rebuild the design outputs.
