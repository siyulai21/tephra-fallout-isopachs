# How sensitive is the supplied Tambora map?

The integral of the fitted median surface changes from **118.91 to 111.48 km³** when two positions are moved to the compilation coordinates and six questionable points are removed. This 6.25% reduction hides much larger opposing effects. The measured inputs and the extrapolated field both change. The comparison diagnoses leverage. It does not estimate an error bar or choose a new field edition.

[Recorded plan](PLAN.md) · [Evidence behind the switches](../README.md) · [All 25 surveys](surveys.csv) · [650 row decisions](conditions.csv) · [Survey fingerprints and settings](experiment.json)

![Effects averaged across orders, and changes in median-map volume inside and beyond the last observation when including Snellius cores](../changes.png)

## Four switches, 24 orders

The first sixteen rows of `surveys.csv` are indexed by a mask. Add 1 to move both coordinates, 2 to remove Ternate, 4 to remove the three 0.1 cm dust proxies and 8 to remove the foot and Batavia. For each of 24 orders we calculated four log ratios of successive map integrals. The mean log ratios sum to the log of the endpoint ratio. The percentages are exponentiated, so they combine multiplicatively. The ranges span conditional increments. They are not uncertainty intervals.

| Switch | Geometric mean change | Smallest to largest change |
|---|---:|---:|
| Two coordinate substitutions | −1.60% | −2.72% to −0.79% |
| Omit Ternate | +6.43% | +0.51% to +13.13% |
| Omit Bengkulu, Brunei and Banda Island | −9.30% | −16.06% to −3.74% |
| Omit foot and Batavia | −1.30% | −4.06% to −0.03% |

[All increments](orders.csv) · [Means and extrema](effects.csv) · [Separate coordinate changes](coordinates.csv)

An independent calculation from the rounded survey table reproduced the means and interactions using subset weights. A predecessor set of size *k* receives weight 1 / (4 × C(3, *k*)). Each switch retains its sign over the 24 orders. The individual coordinates need not. Moving T84-27 alone takes the supplied integral from 118.91 to 117.55 km³, but after the other three switches it raises 112.37 to 112.99. Moving 167 alone lowers both. Joint changes differ from adding individual differences by −0.044 and −0.073 km³ respectively.

**Exploratory follow-up.** In [four matched contrasts](distal-pair.csv), removing Ternate increases the integral by 0.51–1.77% if the dust proxies remain and by 10.26–13.13% if they are removed. The latter comparison highlights the disproportionate leverage of a thin assigned point after the other distant constraints disappear. Without the six proxies, the outer sampling radius shrinks from 1,802.45 to 530.10 km and the fraction of map volume beyond it rises from 3.30% to 26.15%. Those are different regions. Subtracting their outer volumes would confound the moving boundary with changes in the field.

## The ship track matters less than bed interpretation here

Use the reduced survey and change only its Snellius evidence. All these comparisons use the **same** outer support radius. It is the largest axis-corrected equal-area radial coordinate, not a geodesic distance or the boundary of the sampled polygon.

| Treatment | Sites | Map km³ | Beyond 530.1 km, km³ | Vent median cm |
|---|---:|---:|---:|---:|
| 2014 positions | 20 | 111.48 | 29.15 | 60.54 |
| Station starts | 20 | 110.17 | 28.18 | 61.98 |
| Interpolated at wire time | 20 | 110.23 | 28.24 | 61.96 |
| Station ends | 20 | 111.10 | 28.67 | 61.90 |
| Wire, omit 180 | 19 | 96.45 | 22.37 | 70.66 |
| Omit all four | 16 | 97.61 | 19.58 | 81.31 |

[Marine comparisons](marine.csv) · [Shared-radius differences](extent.csv)

Station starts and ends differ by 0.93 km³. Omission of 180 alone reduces the wire result by 13.78 km³ (12.50%). Removing the other three then increases it by 1.16 km³. The probability assigned to the 192 km local scale drops from 0.991 to 0.911 to 0.842, even as the vent median increases. Recovery and geographic leverage are related but distinct problems.

An independent review suggested the **post hoc** common-radius decomposition in panel B. Including all four relative to omission adds 12.62 km³, of which 8.66 km³ (68.66%) lies beyond the common outer radius. By contrast, adding the three without 180 reduces volume inside by 3.95 km³ and increases it beyond by 2.79 km³. The two signed terms oppose one another. The outside-to-net ratio can be negative or exceed one. No region inside that radius is assumed completely observed. A mixed marine deposit may include real fallout as well as redistributed material. Deletion can remove information along with bias.

## Model and replay

[Plan saved before fitting](https://github.com/siyulai21/tephra-fallout-isopachs/commit/2241780ca45fcf119ec67396d12c49120d5dcbc2) · [Driver revision](https://github.com/siyulai21/tephra-fallout-isopachs/commit/ba732b9e12b7d3a8f237a8326b2db9e2f052553b) · [Fitting code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_legacy.py) · [Exact numeric replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_numeric.py) · [Effect calculations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_effects.py)

Each survey was fitted separately with 225,792 proposed components, the accelerated backend, no supported near-vent direction and crosswind-polar continuation. All recorded numerical checks passed. The ordinary reproducible comparison uses the 20-point, 144-bearing rule. The largest relative difference from the 12-point, 72-bearing integration was 2.43 × 10⁻⁷, below the planned 1% refinement trigger. Agreement between these rules checks numerical integration only. This is the integral of a pointwise median over the complete Earth, distinct from the median of a distribution of coherent volumes. No occurrence, new site or alternative unit treatment was added.

From the repository root a standard Python interpreter can check the archive **without fitting or importing the scientific environment**.

```sh
python -S -m benchmarks.wrapped_angular.tambora_numeric
python -S -m benchmarks.wrapped_angular.tambora_effects
```

The [40 distinct numeric positions](numeric.csv) record the actual projected coordinates and log thicknesses. Library versions can differ in the final bits. The first command checks forward ellipsoidal LAEA independently using [Snyder (1987), USGS PP 1395](https://doi.org/10.3133/pp1395), allows a micrometre in projected position, and rebuilds the **exact** binary fingerprints from the archived values. This is possible because the historical design contains only point data with zero supplied log error. The second checks the 650 row choices against the source data, protocol, fit identities, 25 compact checkpoints and all six derived tables. No service, private file, saved posterior or prior chat is needed.

For a full numerical repeat use the [tested environment](../../../../requirements-tested.txt), the linked driver revision and a new output directory. The following commands are deliberately distinct from routine verification.

```sh
python -m benchmarks.wrapped_angular.tambora_legacy --output results/tambora-new
```

For interruption recovery, rerun with the same output directory. Completed profiles are keyed by code, numerical backend, source and evidence. A job can stop between surveys. To test recovery only, copy the released `checkpoints` into an empty scratch directory before running the driver there under matching versions. An environment mismatch may cause real refits. The archive was checked by copying only the checkpoints and reconstructing `conditions.csv`, `experiment.json` and `surveys.csv` byte-for-byte in the reference environment. Compare alternative reruns with the archive in a separate directory. `tambora_numeric --extract` accepts the original evidence fingerprints only when the resulting data match the target survey table. `tambora_effects` expects the exact recorded run. Preserve a different run under its own identity.
