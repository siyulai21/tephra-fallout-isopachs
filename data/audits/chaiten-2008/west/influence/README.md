# How one coastal observation changes the fitted field

Adding the estimated 2 mm at Chumildén increases the Earth integral of the median thickness map from **0.33986 to 0.38122 km³**. The increase is 12.17%. About **84% of that increase lies east of the vent**, although the observation is to the northwest. At F30, the closest earlier station, the latent median more than doubles, farther from the plotted 1 mm. A local observation can change thickness far away because the field shares parameters across directions and distances. The larger eastward integral is a model response. No new eastern volume was measured.

This is the [registered comparison](PLAN.md) following the [pre-inclusion prediction check](../challenge/README.md). It uses the asynchronous survey **before adding Lago Teo**. The only addition to the 328 original sites is a remaining-bed estimate during the 2 June visit. Its position, precision and origin are uncertain. See the [evidence checklist](../CHECKLIST.md). A conditional fit that shifts toward this observation cannot validate the observation, the wind history, the fallout component of the bed or the model's extrapolation.

![Coastal profiles and changes in integrated median thickness by sector](influence.png)

## All seven scenarios

Volumes below are Earth integrals of the 25th percentile, median and 75th percentile **maps**, in km³. These three values do not form an uncertainty interval for joint volume. The point column gives the latent median in mm at the original settlement position in every run. The timing columns give measured seconds on one low-priority worker in a shared environment. They describe this replay, including the integration of both saved posteriors.

| Scenario | 25% map | Median map | 75% map | Median change | Settlement | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier, omit | 0.26667 | 0.33986 | 0.44232 | — | 0.00872 | 79.42 | 1236.46 |
| Coastal, 2 mm | 0.27106 | 0.38122 | 0.55051 | +12.17% | 0.6426 | 83.10 | 1227.62 |
| Locality label | 0.26924 | 0.37854 | 0.54595 | +11.38% | 0.5695 | 81.92 | 1227.50 |
| 1 mm | 0.26883 | 0.37209 | 0.52744 | +9.48% | 0.4140 | 91.80 | 1360.34 |
| 4 mm | 0.27598 | 0.39258 | 0.57560 | +15.51% | 1.0120 | 89.30 | 1328.71 |
| Interval 1–4 mm | 0.26984 | 0.37678 | 0.53969 | +10.86% | 0.5213 | 109.33 | 1646.43 |
| Added log error | 0.26978 | 0.36874 | 0.51665 | +8.50% | 0.3213 | 97.32 | 1501.98 |

The last five rows change one assumption at a time. The official locality label moves the point 2.30 km. The 1 and 4 mm readings, interval, and extra independent natural-log standard deviation ln(2) probe sensitivity. None is a reported bound or a measured uncertainty. Across these tests the assumed likelihood and amount matter more to the median integral than using the second administrative location. A different origin for the entire bed could justify exclusion, which remains the 328-site control.

## Spatial consequences and conflicts

[Pointwise latent predictions](sites.csv) cover the smooth modeled thickness. At the settlement the central 95% interval changes from 0.00090–0.0919 to 0.139–2.810 mm. At the broader locality label the median changes from 0.01194 to 0.7251 mm, with central intervals 0.00139–0.1118 and 0.166–3.025 mm. The first and second rows use the same query positions. Relative changes on [the three 250 m screens](screens.csv) are large partly because earlier thicknesses were very small. On the 156 entity points, latent medians rise by factors 64–77, an increase of 0.591–0.723 mm. The broader 462-point locality screen gives factors 45–78 and differences of 0.591–0.967 mm. A separate land-mask definition within 5 km gives 46–80 and 0.583–0.859 mm across 527 points. Because these screens overlap, use them only for position checks. See [individual medians](nodes.csv.gz).

At F30 (A5c-354), the underlying plotted estimate is 0.1 **cm**, or 1 mm. The latent median and central interval move from 4.92 [2.22, 11.26] to 10.34 [3.45, 32.82] mm. The latent interval excludes the measured estimate even before adding Chumildén. The observation process allows additional bed variability. This comparison points to local tension and does not supply a calibrated test of an individual reading. It argues for checking angular smoothness, chronology and observation support together before a physical interpretation.

The [sampled reaches](reach.csv) and [profiles](profiles.csv.gz) cover three geodesic rays every 0.5 km out to 150 km. On the central bearing 339.26°, the last sample at or above 0.1 mm shifts from 19.5 to 95.0 km. At 0.5, 1, 2 and 4 mm the corresponding changes are 13→42, 11→29.5, 9.5→21 and 7.5→15 km. No threshold has a sampled gap. On the right flank, the 4 mm scenario still reaches 0.1 mm at 150 km. This is a truncated profile. No closed contour or unsampled crossing distance follows from these discrete checks.

## Sector accounting

[All integrals and diagnostics](fields.csv) use vent-centred equal-area coordinates. West means negative easting, with northeast and southeast dividing the rest by the sign of northing. The 30 km partition uses equal-area radius. These are geometrical sectors and may differ from local geodesic directions at great distance.

| Increase, million m³ | West | Northeast | Southeast | Total |
|---|---:|---:|---:|---:|
| Whole domain | 6.77 | 22.97 | 11.62 | 41.36 |
| Inside 30 km | 3.35 | 14.24 | 17.23 | 34.82 |

All regional and global numerical checks pass. The maximum fractional difference in the two Earth integration rules is below 4.8 × 10⁻⁷, but hard sector edges cause larger changes, up to 1.76% for an individual sector. To check the eastern fraction, let `d` be the finer total change and `w` the western change. Sum the absolute differences between integration rules for the two fields as `e` for the total and `u` for west. For the total use the maximum fractional change across quartile maps times each median integral, conservatively. The eastern share lies between `1 − (w+u)/(d−e)` and `1 − (w−u)/(d+e)` for either computed rule, about 83.45–83.84%. These bounds only compare the two rules. Further discretization error, sampling design and structural uncertainty remain. The 84.2% inside 30 km and the 83.6% east count partly overlapping areas.

## Replay

[Hashes](SHA256SUMS) and [the receipt](receipt.json) bind the two signed fields, input tables, plan, scripts and checks. Use `.venv/bin/python -m benchmarks.andes_chaiten_influence --verify` to check the archived comparison without refitting. The full replay below reads the exact 328- and 329-site packets and recomputes five alternatives. Each packet needs `artifacts.json`, `report.json`, `posterior.npz` and `earth-integrals.json`. Both original map-integral checks returned zero relative difference.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
engine=$(mktemp -d)
git archive 5570b366e13399526e18171dbd93b0278c415418 src data/datasets.json | tar -x -C "$engine"
root=comparisons/wrapped-angular-covariance
PYTHONPATH="$engine:$PWD" .venv/bin/python -P -m benchmarks.andes_chaiten_influence \
  --before "$root/chaiten-west/before" --coastal "$root/chaiten-coast/principal" \
  --cache results/andes/influence-replay --verify
.venv/bin/python -m benchmarks.andes_chaiten_influence_plot --output results/andes/influence.png
```

A fresh cache gives a complete recomputation. Reusing it resumes checked scenarios. Numerical libraries can affect byte equality. To inspect a different outcome omit `--verify` and specify `--output results/andes/coastal-trial`. The PNG is a rendering of the verified tables.
