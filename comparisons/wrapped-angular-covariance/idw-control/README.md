# How well do local observations predict withheld bed thickness?

**Which beds count most?** The main score gives equal weight to each region with measurements. [Reweighting the same forecasts](balance/README.md) reverses the arithmetic IDW comparison on missing quadrants. Geographic and distal averages still favour the wrapped bed.

[Protocol](PROTOCOL.md) · [Source manifest](manifest.json) · [Case scores](scores.csv) · [Fold scores](fold-scores.csv) · [Numerical checks](folds.csv) · [Measured pairs](pairs.csv.gz) · [Support](support.csv) · [Replay receipt](receipt.json) · [Mount St. Helens follow-up](HELENS.md)

**On geographic holdouts in the original 29 surveys the wrapped bed median beats inverse-distance weighting in 25 cases on the arithmetic scale and 24 on the geometric scale.** On quadrant holdouts the geometric control has the smaller mean error even though wrapped wins in 19 of 28 cases. In a few folds the wrapped predictions are far too small across most or all measured sites. Passing fit diagnostics does not preclude this failure.

These are retrospective tests. Work on the [La Palma raster](../../../data/audits/tajogaite-2021/README.md) and wider catalogue motivated the choice of control. The [protocol commit](https://github.com/siyulai21/tephra-fallout-isopachs/commit/ccf1e27d171cd5e1400c26be02f734cd8d785d2a) fixed the comparison before the controls were run. The 29-case catalogue at [61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/commit/61df518fd05b28c0ea04cea0beaa04af0586c3d4) stays fixed even after a field edition changes. [Later editions](#separate-editions) have separate receipts and never enter these means.

## Measured thickness as the target

The outcome is local reported bed thickness in cm. We use positive measurements, including published thickness equivalents when the field edition regards them as measurements. We omit lower limits, intervals, upper limits and pseudo-observations as score targets. Source-specific biases such as compaction and loading conversion remain. The **bed median** predicts an observed bed, allowing for local variability. The **primary median** targets a latent field. Their predictive performance against site readings can differ. Neither ranking validates a source volume.

The primary loss is the absolute value of the natural logarithm of predicted divided by measured thickness. Zero is exact and 0.693 is a factor of two in either direction. Average within each scored fold, average those folds within each case, then average cases within each design. The three designs reuse sites. Their results remain separate. No independent-row significance tests are attached.

| Holdout | Cases | Scored folds | Measured | Wrapped bed | Arithmetic IDW | Geometric IDW | Constant | Wrapped primary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic | 29 | 116 | 2,622 | 0.7922 | 1.1237 | 0.9968 | 1.3069 | 0.8250 |
| Quadrants | 28 | 96 | 2,500 | 1.3740 | 1.5200 | 1.2821 | 1.4058 | 1.3794 |
| Distal | 29 | 29 | 696 | 0.9871 | 1.3421 | 1.1773 | 1.6794 | 1.0102 |

| Holdout | Bed better than arithmetic | Median case difference | Bed better than geometric | Median case difference | Bed better than constant |
| --- | ---: | ---: | ---: | ---: | ---: |
| Geographic | 25/29 | −0.2857 | 24/29 | −0.1675 | 26/29 |
| Quadrants | 22/28 | −0.3715 | 19/28 | −0.0926 | 18/28 |
| Distal | 20/29 | −0.3060 | 17/29 | −0.1634 | 23/29 |

![Mean absolute log errors of bed minus each local control by survey and design. A blue negative difference favours wrapped and an orange positive difference favours IDW. Hudson has no archived quadrant fold. The extreme Cordón Caulle quadrant differences are +6.88 and +7.10.](by-case.svg)

The [numerical values](scores.csv) include per-case signs, medians, signed errors, absolute cm errors, fractions above twice and below half the reading and both numerical scopes. The strong geographic gains for Tambora, Mazama and Laacher See coexist with losses to both IDWs for the Campanian Ignimbrite, Enco, Pirehueico and Sakurajima An’ei. The 180-site St. Helens edition loses geographically to geometric IDW and beats arithmetic IDW.

**Direction matters.** On geographic holdouts mean signed log errors are −0.215, +0.710 and +0.391 for wrapped bed, arithmetic IDW and geometric IDW respectively. Mean absolute cm errors are 27.76, 46.06 and 37.51. On distal holdouts mean signed log errors are −0.589, +1.208 and +0.920. The wrapped bed is below half the reading 35.5% of the time there. Arithmetic IDW is above twice the reading 57.0% of the time, geometric IDW 50.5%. These fractions use the same fold and case weights. Neighbour averages cannot go outside the range of their contributing measurements. At a distal extreme that constraint can carry large proximal readings into the tail.

## Cases where the means hide failures

- **Cordón Caulle 2011, quadrants.** In fold 1 the five trainees support predictions for 70 direct measurements. In fold 3 there are 71 trainees and five measured targets. The wrapped bed is below half at all 75. The signed fold means are −6.159 and −11.198 log units. The resulting mean absolute error is 8.679 against 1.801 for arithmetic IDW, 1.575 for geometric IDW and 0.922 even for the location-independent constant. Sparse training alone cannot explain failure in both directions.
- **Mount St. Helens 1980, original quadrants.** With eight trainees for 169 measurements, fold 0 has 160 bed medians below half. Fold 3 has 178 trainees, two measurements, and mean signed log error −6.419. The two stations have the same aggregate fold weight as the 169 in fold 0. See the [comparison with the revised survey](HELENS.md).
- **Distal variation.** The large gains for Tambora involve only seven targets. At Pinatubo layer C and Sakurajima An’ei the bed error exceeds 2.5 log units. A good geographic average offers little assurance about extrapolation at a specific bearing or range.

The [geometry diagnostics](support.csv) classify each holdout against eligible training coordinates. A hull is a planar convex hull in vent-centred ellipsoidal Lambert azimuthal equal-area coordinates. Radial range and nearest distances use WGS84 geodesics. These complementary labels diagnose support. They say nothing about uniform sampling inside a polygon. Subset scores repeat the full hierarchy within each eligible subset, so counts alone cannot reconstruct the all-site mean.

| Design and support | Cases | Measured | Wrapped bed | Arithmetic IDW | Geometric IDW |
| --- | ---: | ---: | ---: | ---: | ---: |
| Geographic, inside hull | 29 | 1,245 | 0.570 | 0.746 | 0.691 |
| Geographic, outside hull | 29 | 1,377 | 0.989 | 1.533 | 1.301 |
| Geographic, nearer than training range | 26 | 246 | 0.894 | 0.998 | 1.134 |
| Geographic, within radial range | 29 | 2,098 | 0.691 | 1.061 | 0.921 |
| Geographic, beyond training range | 28 | 278 | 1.606 | 1.920 | 1.714 |
| Quadrants, fewer than 15 locations | 7 | 399 | 2.226 | 1.827 | 1.612 |
| Quadrants, at least 15 locations | 28 | 2,101 | 1.464 | 1.495 | 1.261 |
| Distal, all outside hull and radial range | 29 | 696 | 0.987 | 1.342 | 1.177 |

## Control construction and exclusions

The two local controls use inverse squared distance weighting (IDW) on at most 15 distinct eligible training positions plus exact boundary ties. We used the exponent and neighbourhood count of [Shatto et al.](https://doi.org/10.1016/j.dib.2023.109949). Here the search is ellipsoidal, identical coordinates are collapsed and source-specific survey selections follow the signed fitting tables. Arithmetic mode averages depths. Geometric mode averages log depths and exponentiates. At repeated locations the corresponding within-location mean is taken first. The constant is the exponential of the median of the distinct-location log means. No parameters were tuned on these forecasts. This test is distinct from replaying the deposited raster.

The principal `fitted` controls include measurements and lower limits at their fitted minima. “Measured” or “direct” means a station encoded as a measurement with no lower-limit flag. This class includes some [estimated depths derived from loading](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md). Intervals and upper limits have no point equivalent in the controls. The wrapped fits retain their censored likelihoods. The `measured` alternative excludes minima from control training too. It leaves the archived wrapped forecasts unchanged. Treat the comparison as a test of these complete prediction procedures given the same spatial masks. It cannot separate the benefits of using interval or upper-bound evidence from the shape of the model.

| Holdout | Direct-only arithmetic IDW | Direct-only geometric IDW | Direct-only constant |
| --- | ---: | ---: | ---: |
| Geographic | 1.1252 | 1.0032 | 1.2340 |
| Quadrants | 1.4287 | 1.2111 | 1.3345 |
| Distal | 1.3520 | 1.1886 | 1.5094 |

Across the three designs, the archived 8,252 holdout events comprise 5,818 measured readings, 1,240 minima, 604 upper limits and 590 intervals. Eight pseudo-rows in the original inputs have no assigned event. The [separate event assessment](../../field-validation.csv) scores reported limits against their actual qualifications. No deterministic control is assigned an invented predictive distribution or a probabilistic penalty.

We used the exact archived training IDs. The 747 exclusions from occupied train/test splits include buffer and linkage effects. Counts repeat across folds. In the principal control, 3,205 censored training appearances are omitted and 11 repeat appearances are collapsed at existing coordinates. The smallest occupied fold has five fitted point locations and the measured-only minimum is two. Seven principal folds have fewer than 15 such locations. No principal prediction encounters a zero distance or extra boundary tie. The [tests](../../../tests/test_idw_control.py) also cover zero or one eligible location, pole and dateline equivalences, ties, extreme dynamic range, masked stations and failed diagnostics.

All 245 archived splits passed the frozen numerical checks, with no missing or invalid pairs. The [261 expected slots](folds.csv) include 16 absent quadrants, among them all four for Hudson. In four occupied quadrants the only holdouts have a limit or interval (B-Tm, Campanian Ignimbrite, Huilo and Pollena, each fold 3). There is no measured score in these slots. The `clean` and `all_finite` summaries agree here. A failed numerical check would remain visible in the fold and pair files and would exclude the fold from the clean summary. For source or identity errors replay writes a failure record and raises. A default error record in `results/idw-control/failure.json` describes the failed attempt alone.

## Separate editions

The following are additional descriptive results under the same rules. They are not part of the frozen cohort. The linked folders contain full receipts, numerical flags, qualified target counts, station predictions and both policies.

| Edition | Design | Measured | Wrapped bed | Arithmetic IDW | Geometric IDW | Constant |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Calbuco 2015, original](additional/calbuco-2015-082379dba0d4/) | Geographic | 145 | 0.9843 | 1.5567 | 1.3729 | 2.3655 |
| | Quadrants | 145 | 1.9448 | 2.9328 | 2.5933 | 1.7099 |
| | Distal | 33 | 0.9657 | 2.0439 | 1.5897 | 2.7947 |
| [Calbuco 2015, primary](additional/calbuco-2015-337d8d3a0568/) | Geographic | 137 | 0.8782 | 1.5219 | 1.3284 | 2.3852 |
| | Quadrants | 137 | 1.9030 | 2.9340 | 2.5919 | 1.6913 |
| | Distal | 31 | 1.0852 | 2.2298 | 1.7509 | 2.9823 |
| [St. Helens, 206 sites](additional/mount-st-helens-1980-220e8829c503/) | Geographic | 180 | 2.1443 | 1.3264 | 1.0244 | 1.7043 |
| | Quadrants | 180 | 2.9762 | 1.6732 | 1.3013 | 1.0268 |
| | Distal | 52 | 3.5412 | 2.3497 | 1.2927 | 2.3754 |
| [Tajogaite 2021](additional/tajogaite-2021-e6b56d96e9bb/) | Geographic | 262 | 0.5902 | 1.1914 | 1.0112 | 1.4917 |
| | Quadrants | 262 | 0.6560 | 1.0595 | 0.8379 | 1.3385 |
| | Distal | 71 | 1.0386 | 1.4670 | 1.2450 | 2.6907 |
| [Fuji, Speedway correction](additional/fuji-1707-85046b8724f0/) | Geographic | 69 | 0.7230 | 0.9103 | 0.8138 | 1.1010 |
| | Quadrants | 69 | 1.1321 | 1.0521 | 1.0638 | 1.0488 |
| | Distal | 18 | 1.3991 | 1.0270 | 0.8159 | 1.3200 |

- **Calbuco, primary.** [Source corrections](../../../data/audits/calbuco-2015/primary/README.md) change the measured targets. In quadrant 0 the three training positions still leave all 133 measured depths underpredicted, 129 by over a factor of two. Bed log error is 5.067 against 1.872 for geometric IDW. Rebuild this edition with `PYTHON=python sh comparisons/wrapped-angular-covariance/idw-control/replay-release.sh calbuco-2015`.
- **Calbuco, original.** Quadrant 0 has only three training positions, 141 direct measurements and 60 test intervals. Bed error on those measurements is 5.173, with 137 predictions below half. Each of the other two occupied quadrants holds out only two direct readings. Equal-fold averages mask this imbalance. The constant is competitive.
- **St. Helens.** All three scores exceed the three deterministic alternatives. Geographic error in centimetres favours the bed over IDW, with 1.80 cm against 2.34 and 1.89. Small absolute misses can still be severe on the relative scale in thin deposits. See [paired evidence and training changes](HELENS.md). In a subsequent [controlled refit](FIXED-MASK.md), adding the eligible minima as points and intervals as intervals to the same revised training masks raises geographic error from 1.766 to 2.144. Most deterioration occurs in the remote eastern deposit.
- **Tajogaite.** Geographic scores on Shatto's 253 direct totals and Bonadonna's nine are 0.592 and 0.611 for the bed. At the 14 directly measured sites within 1 km, bed error 0.522 and primary error 1.133 compare with arithmetic 0.610 and geometric 0.597. At 23 sites at least 10 km away, bed error rises to 1.394. In quadrant 2 the wrapped bed loses to both controls on 43 measured targets. See the [support table](additional/tajogaite-2021-e6b56d96e9bb/support.csv) and [field and volume checks](../../../data/audits/tajogaite-2021/SENSITIVITY.md).

- **Fuji.** The [corrected bed fit](../../../eruptions/fuji-1707/README.md) has the lowest mean absolute log error on geographic blocks. It loses to both distance controls and the constant on angular quadrants and the distal band. The 18 distal tests repeat geographic block 3 with the same training rows, so these provide a single check of that part of the deposit.

## Reproduce

Run from the repository root with the repository Python environment active. The [baseline copy](baseline/README.md) retains the original registry and the superseded forecasts, partitions and reports for St Helens and Fuji. The Tambora field edition superseded the original 26-site packet. Both verification commands now read its three historical files directly from Git at [61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). A shallow checkout can fetch that revision with `git fetch --no-tags --depth=1 origin 61df518fd05b28c0ea04cea0beaa04af0586c3d4`. All SHA-256 comparisons for input archives use exact file bytes. Generated gzipped output is verified by decompressed bytes.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=comparisons/wrapped-angular-covariance/idw-control
python -m benchmarks.wrapped_angular.idw_control --verify
python "$d/crosscheck.py"
python "$d/plot.py" --verify
python -m pytest -q tests/test_idw_control.py
```

For a full history check, add `--check-pin` to the first verification command. The [main replay](../../../benchmarks/wrapped_angular/idw_control.py) verifies point and qualifier classifications, signed partitions, target identities, fit diagnostics and output hashes. Replace `--verify` with `--write` to rebuild its five tables and receipt. Run [plot.py](plot.py) without `--verify` to redraw the original cohort. The [independent calculation](crosscheck.py) uses a separate field classifier, scalar WGS84 distances, a complete sort, direct reciprocal squared weights and scalar sums. The two implementations share the geodesic library. They agree to relative tolerance 10⁻¹⁰ on all 11,636 original prediction rows and 646, 824, 1,190 and 312 later rows respectively, including nearest and last distances, neighbour counts, effective counts, both IDWs, constants, measured targets and archived medians. The tests independently reconstruct the aggregate losses from stored pairs.

To **verify** a later published case use the registry slug. To **write and verify** a new signed edition, use [replay-release.sh](replay-release.sh) after its registry and results have been published. Each receipt identifies the input, report, heldout and partition hashes. The first twelve hex characters of the hash over these digests distinguish editions. A change to any of the four files produces a separate folder, so keep prior directories for historical comparison.

```sh
python -m benchmarks.wrapped_angular.idw_control --verify --published tajogaite-2021
python "$d/crosscheck.py" --published tajogaite-2021
PYTHON=python sh "$d/replay-release.sh" fuji-s22 chaiten-2008
```

For an older signed folder no longer selected by the registry, replace `--published SLUG` on both verification commands with `--additional SLUG INPUT_CSV RESULTS_FOLDER`, supplying the precise files matching that edition. This mechanism can also verify a signed local release before it enters the registry. Never fold additional releases back into the original 29.
