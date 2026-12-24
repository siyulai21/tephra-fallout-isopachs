# Calbuco 2015 · what controls the extrapolation?

**These are sensitivities of the original 205 sites.** For the changed membership see the [primary edition](primary/README.md). Treating nine nominal trace values as measured depths reduces the integral of the pointwise median map by 37.5%. Restoring two ambiguous 1 cm readings as measurements raises it by 41.6%. In these comparisons the effects dwarf that of removing six proximal lake beds. Both 1 cm reports actually carry an upper bound in the [recovered source](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md). Preserve the scenarios as tests of the transcription choices. They cannot establish which material was primary. [Station decisions](README.md)

[Model checks and ray probes](wrapped-sensitivity.csv) · [Bearing and range partition](direction/partition.csv) · [Radial rings](direction/rings.csv) · [Geometry and checksums](direction/direction.json) · [Site ledger](localities.csv)

## Refits

The table compares Earth integrals of the conditional pointwise median thickness field in bulk km³. The reported quartile-map integrals of the principal are 0.3717, 0.5928 and 1.0326 km³. For comparison, integrating coherent field draws first gives a posterior median **total** of 0.7805 km³, with conditional 95% limits 0.3731–3.2236 km³. The latter also depends on spatial covariance. The refits below evaluate only the three pointwise maps. These rows cannot bound the true deposit or replace a posterior interval.

| Change from principal | n | Median map, km³ | Change | Last ≥1 mm toward Junín, km |
|---|---:|---:|---:|---:|
| Principal | 205 | 0.5928 | — | 480 |
| Take the nine trace candidates as 0.01 cm | 214 | 0.3708 | −37.45% | 350 |
| Restore V-Cz.18 and V-CAL002 at 1 cm | 207 | 0.8395 | +41.61% | 530 |
| Omit V-Cz.19 and V-Cz.n.a.1, both 0.01 cm | 203 | 0.5917 | −0.19% | 465 |
| Omit the 22 fitted V-Cz. records | 183 | 0.4904 | −17.27% | 405 |
| Omit all six fitted lake cores | 199 | 0.5924 | −0.06% | 480 |
| Treat the three mud-affected lake beds as upper limits | 205 | 0.5945 | +0.29% | 480 |
| Omit the three port-scale observations | 202 | 0.5916 | −0.20% | 480 |
| Omit polar reconstruction RO-DF07 | 204 | 0.5925 | −0.05% | 480 |
| Count V-CAL026 separately from R-C41 | 206 | 0.5922 | −0.10% | 480 |
| Omit both members of all 13 fitted pairs within 150 m | 182 | 0.5953 | +0.41% | 475 |
| Omit R-C11, the sole fitted copy of R-C11/R-C22 | 204 | 0.4858 | −18.04% | 445 |
| Omit R-C4 and V-DB290415-5, 58 and 55 cm | 203 | 0.6395 | +7.87% | 480 |
| Omit V-Cz.14–16, three 2 cm estimates near Villa La Angostura | 202 | 0.5895 | −0.55% | 480 |

Each row starts again from the principal. The nine Reckziegel-feed values include seven matched to the compilation with a documented convention for traces, plus two possible applications of that convention. A code for visible ash establishes no positive ceiling. The original Van Eaton entries at Cz.19 and Cz.n.a.1 are both below 0.01 cm. Omitting those records answers a different question from using their thresholds as upper bounds. Only two flagged 1 cm observations are reinstated together. Their respective fitted medians change from 0.0915 and 0.0142 cm to 0.1367 and 0.0469 cm, well below the reinstated values even after the change. The newly recovered Table S3 reports <1 cm at both sites.

The largest *omission* effect comes from a single northern location. At R-C11 the principal median field gives 0.00921 cm versus the reported 0.03 cm. The omitted record is also the farthest station, so its removal changes both the training geometry and the outer radial break in the quadrature. Likewise the rise after dropping the two thickest proximal values demonstrates that refitting changes the shape and extrapolation of the field. The changes do not measure the physical contribution from the deleted sites. The small net effect from lake or [closely spaced](near-pairs.csv) stations does not demonstrate local independence or preservation.

The last column samples the principal and each refit at 5 km spacing to 1,500 km along the WGS84 geodesic from the vent through V-Cz.9 (41.1664°). The CSV also tests ≥1 cm and rays through R-C18 and R-C23 (239.2893° and 355.3516°). A last qualifying sample can follow intervening subthreshold gaps. It does not locate a deposit edge. Eleven fixed probes retain the latent medians in cm for local comparisons.


## Where the principal extrapolates

The largest open arc free of numerical stations runs clockwise from **102.93857° to 341.91442°** (V-Chile_n.a.9 to V-627), 238.97585° or 66.38% of the compass. These are WGS84 initial bearings from 72.618°W, 41.33°S. Two unclear zeros (V-Chile_n.a.10 and .11 at 12.25 and 10.42 km) and one occurrence (R-C18 at 30.95 km, also printed as c7) fall inside the gap in the archive. They matter to the geological interpretation even though none supplies a number for the fit. The median field at R-C18 is 0.276 mm. Agreement with a trace cannot be tested without a detection or reporting threshold.

| Equal-area radius, km | Median map, km³ | Inside gap, km³ | Gap share of band | Band share of Earth |
|---|---:|---:|---:|---:|
| 0–3 | 0.02629 | 0.01450 | 55.17% | 4.43% |
| 3–30 | 0.08936 | 0.01021 | 11.42% | 15.07% |
| 30–300 | 0.14963 | 0.00200 | 1.33% | 25.24% |
| 300–509.31 | 0.08548 | 0.00052 | 0.61% | 14.42% |
| Beyond 509.31 | 0.24205 | 0.00090 | 0.37% | 40.83% |
| Earth | 0.59282 | 0.02813 | 4.74% | 100% |

The bearing gap contributes 2.95%, 4.74% and 7.73% of the respective quartile maps. Much of that extrapolation sits close to the vent. The far greater concern for the total is the long tail along the measured directions. Outside the **maximum station radius**, the three integrals still contribute 0.1214, 0.2421 and 0.5115 km³, respectively. Of the median field's 0.2421 km³ there, 99.63% lies outside the gap. Fully 45.42% of its global integral lies in the union of the outer annulus and the bearing gap. Other parts of the field also interpolate across substantial holes, including unsampled distances along nominally covered bearings. These percentages measure exposure to extrapolation under this model. They cannot establish where ash was absent, quantify error, or assign missing mass.

Published bulk estimates also differ. [Romero et al.](https://doi.org/10.1016/j.jvolgeores.2016.02.027) give 0.267–0.277 km³ and [Van Eaton et al.](https://doi.org/10.1002/2016GL068076) give 0.58 km³ with uncertainty of about 0.28 km³. The two-pulse surveys partly overlap the evidence here. Their estimates neither validate the long tail nor justify truncating it at the last station. The large effect of R-C11 suggests that resolving thin observations downwind and beyond the current survey is especially valuable. [Original sources and remaining gaps](SEARCH_AND_GAPS.md) document the field priorities.

### Geometry and numerical checks

The two quadratures use 12 × 72 and 20 × 144 nodes per band, respectively. The table uses the latter (rule 1). Radial breaks reproduce the signed Earth calculation using its axis-adjusted Lambert azimuthal equal-area radius. This differs from surface range, especially far from Calbuco. The direction of each node is computed by inverse projection and an ellipsoidal geodesic, preserving the initial bearing convention of the site audit. No azimuth relative to the projection axes is used as a proxy.

For each circle the script checks the bearing at 32 samples per angular interval. It requires one strictly decreasing revolution, two unambiguous crossings in the same two edges under both meshes, no node at either boundary, steps below 90° and clearance over 150 km from the ellipsoidal antipode. Within both bracketing edges it locates the boundary with a scalar Brent solve. It integrates the periodic piecewise-linear interpolant of the positive thicknesses in chart angle, splitting only the two cut edges. This conserves the full ring integral because the signed quadrature gives equal angular weights on each ring. If winding, sampling or root checks fail, the whole ring stays unresolved and both possible limits for the gap share are reported.

All 160 sampled rings (18,720 quadrature nodes) passed, with maximum sampled bearing change under 0.16° and minimum sampled antipode clearance over 1,880 km. These finite checks do not imply regularity arbitrarily close to the antipode. The global median gap integral changes from 0.02818 to 0.02813 km³ on refinement. Classifying whole nodes by their centres would give 0.02698 and 0.02845 km³. In the outermost band even the linear rule changes from 0.000916 to 0.000899 km³. Ring agreement on global sums alone is a poor guide to precision at a sharp boundary.

## Replay

[Fit script](../../../benchmarks/andes_calbuco_sensitivity.py) · [Geometry script](../../../benchmarks/andes_calbuco_direction.py) · [Reference results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/eruptions/calbuco-2015/results/wrapped-angular-covariance/README.md).

All 14 surveys resolve to `crosswind-polar` (`wrapped-angular-dilution-v3`). There is insufficient directional support for the default local continuation. An early checkpoint for the trace experiment printed the requested mode, `wrapped-angular-local-direction-v6`, in its protocol field. The fit already used the automatic fallback. The correction replaced that label and recorded the realized continuation after independently reconstructing the training geometry. The numerical results did not change. The replay checks the realized mode per survey, rather than hard-coding it in the fit. Both the regional numerical and Earth integration checks passed for each row. The alternative fits skip joint draws, renderings and held-out validation. All effects here are conditional on the same field model and the specified evidence choices.

From the repository root, check the input digests, effective modes, saved diagnostics, bearing geometry, ring totals and partitions without refits.

```sh
.venv/bin/python -m benchmarks.andes_calbuco_sensitivity --verify
.venv/bin/python -m benchmarks.andes_calbuco_direction --verify
.venv/bin/python -m pytest -q tests/test_andes_calbuco_sensitivity.py
```

**What counts as a match.** The [check](../../../benchmarks/andes_calbuco_direction.py) locks the receipt and both geometry tables to their archived bytes. The local reconstruction independently checks every ring. A repeat on PROJ 9.5.1 instead of 9.8.1 changed the projected outer station radius by three floating-point steps and shifted the interpolated cuts by at most 6.1 mm of **integration-disk arc**, without moving a node across a cut. Reassigning the same node masses using the new cuts changed volumes by at most $9.71\times10^{-9}$ km³ and shares by at most $9.40\times10^{-9}$ of the whole. All 160 rings passed their original winding and cut checks.

The cross-platform check was defined after this discrepancy. It requires the identical cut edges, node counts and winding check, allows eight representable steps of recalculation at the outer station radius, and checks each cut within 0.002 of a segment and 1 cm along that circle. The maximum bearing increment must agree within $10^{-5}$ degrees and remain under 0.16°. Recalculated assignments must agree to $2\times10^{-8}$ for both km³ and whole-map fractions. These are arithmetic checks of this edition using identical masses. They do not bound field or integration error. Rebuilding from the signed posterior with `--principal --verify` still requires identical bytes.

On another Linux runner the header then failed strict equality after allowance for radius, without identifying the field. We now separate reassessment of inverse geodesics from the archive itself. On the original host, a separate implementation of the same geodesic algorithm (GeographicLib for Python 2.1, `Geodesic.WGS84.Inverse`, initial azimuth modulo 360°, distances in km) gave the same five gap-station bearings including its endpoints. Over all 205 numerical sites and the excluded archive sites the largest differences from pyproj were $2.20\times10^{-12}$ degrees and $1.42\times10^{-12}$ km, rounded up. The implementations share the Karney algorithm. This checks arithmetic, not the vent, choice of stations or geological interpretation.

A local inverse result may differ by $10^{-10}$ degrees or $10^{-10}$ km. Even the angular allowance at Earth's largest integration radius corresponds to less than 0.023 mm of arc on a circle with that radius. Each nonzero difference is reported. Station identities, order, reading classes, vent, fixed radii, file digests and integration rules stay exact. Local bearings still drive the independent geometry and mass checks above.

A full replay uses the [signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/eruptions/calbuco-2015/results/wrapped-angular-covariance/report.json) for the principal and refits the other 13 tables. Recover its engine from history so later incidental source changes do not invalidate the digest. Run in a fresh scratch directory and keep the working checkout intact.

```sh
work=$(mktemp -d)
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab src data/datasets.json | tar -x -C "$work"
export PYTHONPATH="$work:$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git archive 386a8fb7f7222a65d96ef79d29ab0f33e3f326d0 eruptions/calbuco-2015/results/wrapped-angular-covariance | tar -x -C "$work"
principal="$work/eruptions/calbuco-2015/results/wrapped-angular-covariance"
.venv/bin/python -P -m benchmarks.andes_calbuco_direction --principal "$principal" --verify
.venv/bin/python -P -m benchmarks.andes_calbuco_sensitivity --principal "$principal" --output "$work/run.csv"
cmp "$work/run.csv" data/audits/calbuco-2015/wrapped-sensitivity.csv
```

The reference CSV SHA-256 is `9bfc54422e761f44da59715023510b36adc09c4fb1b019b880bbe274cd2e21bd`. Bitwise replay requires the same numerical stack. Inspect any differences before interpreting them. The directional replay checks both signed binary and integral file identities, and recomputes each cell from the principal posterior.
