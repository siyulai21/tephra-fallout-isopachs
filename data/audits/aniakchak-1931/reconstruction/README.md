# Aniakchak T1 reconstruction

**Decision on 18 December 2026 UTC.** Publish the [opening fall at Main Crater](../../../../eruptions/aniakchak-1931-t1/README.md) provisionally. The reconstruction adds Alaska to the atlas. It supports a thick northern lobe conditional on the mapped ash correlations. Its central footprint conflicts with field observations and its distant extent depends heavily on a few thin beds. Defer a [whole-eruption estimate](../T2.md) until the later airborne deposits can be separated from other material. No new likelihood, site or preferred vent was selected from these comparisons.

[Field readings and sample crosswalk](READINGS.md) · [Signed protocol](../PROTOCOL.md) · [Incomplete-section test](DISTANCE.md) · [Study inputs](../plan.csv) · [Conditional volume draws](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/earth-integrals.json)

## What moves the map?

The [field comparisons](../PROTOCOL.md) integrate each median field by direct whole-Earth quadrature. Interpolating the released grid gives a median integral 0.025% higher. The direction below is the first circular moment of volume in the same 1.5–10 km annulus about Main Crater, clockwise from north. Direction describes deposition. Inferring wind would require additional evidence.

| Choice | Bulk km³ | Bearing | Reason for review |
|---|---:|---:|---|
| 37 sites, Main Crater | 0.04600 | 6.1° | Principal |
| Same sites and origin, polar continuation | 0.04573 | 6.1° | Control |
| Omit the 0–2 cm section at 62 | 0.04557 | 7.3° | |
| Omit six incomplete beds | 0.08943 | 5.6° | Volume |
| Omit the ice section at 45 | 0.04554 | 6.5° | |
| Omit five ash-only assignments | 0.11536 | 323.6° | Volume and direction |
| Omit three repaired positions | 0.06041 | 8.0° | Volume |
| Generic GVP vent | 0.06142 | 13.0° | Volume against both controls |
| AVO vent | 0.04463 | 7.5° | |
| Rim midpoint | 0.04935 | 4.0° | |
| Short ray from site 16 | 0.04424 | 8.2° | |
| Basin centroid | 0.04735 | 5.2° | |
| Omit 64 | 0.04517 | 6.7° | |
| Omit 39 and 44 | 0.04454 | 7.0° | |
| Admit site 15 | 0.04628 | 5.9° | |
| Tick-based positions for 52 and 66 | 0.04592 | 6.2° | |
| Use single labels for seven ranges | 0.04604 | 6.3° | |
| Transform survey and vent from NAD27 | 0.04603 | 4.0° | |

**Ash and incomplete sections.** Retain the [author's assignments](../ash/FIELD.md). Dropping 66 and AC-02 through AC-05 leaves the outer radius at 15.53 km but increases the [largest bearing gap](../plan.csv) from 53.07° to 142.51°. The integral increases 151% and the bearing turns 42.5° westward. The first moment strength falls from 0.581 to 0.304 while the second falls from 0.305 to 0.077. No direction is suppressed. The shift persists at 3–10 km (42.4°). Changing the ash correlation also removes nearly all evidence in a sector, so the change cannot adjudicate the correlation. Dropping all minima shortens the radius to 11.05 km and opens the gap to 59.29°. Its 94% volume increase comes with only a 0.5° change of bearing. The two omissions overlap at 66.

**Repairs and vent.** Retain the [corrected positions](../POSITION.md). Removing 47, 52 and 66 changes the radius to 13.36 km and increases volume by 31%. Repositioning the two map estimates using ticks changes volume by less than 1%. The plausible Main Crater alternatives move the integral by at most 7.3%. The generic GVP location is 3.81 km away and loses directional support. It changes the integral by 33.5% overall and 34.3% against the common polar control. The continuation change alone gives −0.6%. The fixed annulus turns only 6.9° under GVP. Moving the annulus with the origin gives −15.9°, a different spatial comparison. Decline the generic location for this unit.

**Central conflict.** The 0–1 km disk contains 0.00084 km³ in the principal fit, 1.8% of its integral. Every scenario predicts a substantial thickness at 38, with medians from 14.0 to 34.3 cm. The [wall non-detection](READINGS.md) challenges local use of the map even though that disk contributes little volume. In contrast, 50 has a disputed location and predictions of 0.55–1.58 cm. Neither site supplies a calibrated upper bound. Keep the archive predictions available as probes. No fit treats them as tests of measured thickness.

## How much of the estimate depends on extrapolation?

![Removing all six incomplete sections nearly doubles the integral. In the largest model draws almost all the volume lies beyond 30 km.](distance.png)

**A. Removing incomplete sections.** The six sites are split by the radius of the farthest complete bed (11.05 km). The inner group is 46, 47 and 62. The outer group is 52, 53 and 66. The two-by-two comparison was [fixed after the main effect was known](DISTANCE.md), before fitting the two intermediate cases. It tests influence within the released fitting policy. In all four fits the bands stay fixed to the original survey.

| Omission | Inside 11.05 km | 11.05–15.53 km | Beyond 15.53 km | Bulk km³ |
|---|---:|---:|---:|---:|
| None | 0.02281 | 0.00560 | 0.01758 | 0.04600 |
| Inner only | 0.02877 | 0.00883 | 0.03097 | 0.06857 |
| Outer only | 0.02240 | 0.00608 | 0.01952 | 0.04799 |
| All six | 0.02952 | 0.01190 | 0.04801 | 0.08943 |

Removing the inner group first adds 0.02257 km³ and removing it last adds 0.04143 km³. For the outer group the changes are 0.00199 and 0.02086. Averaging the two orders assigns **73.7% of the increase to the inner group**. The 0.01887 km³ interaction makes either order alone misleading. Meanwhile **70.1% of the extra volume lies beyond the farthest original site**. Both majorities hold at both [quadrature resolutions](bands.csv). The largest relative change in a band is below 0.0003%. The results mix distance, depth, direction, preservation and position quality. They cannot establish which group is less reliable or that the larger estimate is more accurate.

**B. Where the largest volumes come from.** In a separate retrospective check, recomputing each of the 32,768 [coherent draws](../../../../benchmarks/aniakchak_1931_draws.py) in five annuli recovers its original volume to relative tolerance 10⁻⁹. Pool the two populations. Select draws by total volume in the middle decile (45th to 55th percentile) or at and above the 97.5th percentile. Compare each draw's *fraction* beyond the three radii. The [quantiles of those fractions](draws.csv) describe each selected group.

Among the 820 largest draws, 820 place most of the volume beyond 30 km, and 470 beyond 300 km. The middle decile counts are 230 and zero out of 3,276. The very high volumes come from assumed persistence of thin fallout over great areas. No survey observation reaches 16 km. Even the [mapped median](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/README.md#catalogue-results) puts 38.2% of its volume beyond the farthest station and 56.6% outside the convex hull. These last two regions overlap.

The conditional median volume is 0.06598 km³. Integrating the pointwise median gives 0.04601 km³. The conditional 95% endpoints are 0.02548 and 1.884 km³. The upper endpoint was 2.077 with 4,096 draws per population. At 16,384 it differs by 13.9% between populations relative to the pooled endpoint, close to the 15% tolerance. Retain the conditional interval with a warning about simulation precision and unverified distal behavior. Neither this calculation nor the pointwise quartile maps account for all field interpretations.

## Which predictions fail?

All four geographic, four quadrant and one distal partition passed the numerical checks. The [nine masks](../validation-masks.csv) agree exactly for trained, withheld and excluded stations. Identify a row by its physical line in the input, starting at 2. The nested buffer was 0.90418 km.

| Test | Original score | Fitted point 95% | Measured beds, score and 95% | Minimum events and score | Intervals and score |
|---|---:|---:|---:|---:|---:|
| Geographic | 2.289 | 94.4% | 24 · 1.889 · 92.9% | 6 · 1.172 | 7 · 3.613 |
| Quadrant | 2.598 | 75.0% | 24 · 2.668 · 75.0% | 6 · 2.125 | 7 · 3.415 |
| Distal | 2.865 | 66.7% | 4 · 2.035 · 75.0% | 5 · 2.727 | 1 · 2.753 |

Scores are mean negative log densities for measured beds or negative log probabilities for events. Retain the original mixed score with minima fitted as points. The [separate scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/field-validation.csv) use the exceedance probability for each minimum. Average eligible folds equally except in the last column, which pools interval reports. Across rows the geographic test covers 22 of 24 measured beds at 95%, missing 45 and AC-01. The distal test misses 51 (2.8 cm against a median prediction of 0.00167 cm).

In the [paired rows](holdouts.csv), depths refer to preserved beds. An empty upper endpoint denotes a minimum. The `lo` and `hi` columns bound the distal minus comparison absolute log error over all compatible depths. The `loss` columns give differences in the class-specific negative log scores. Positive differences penalize the distal predictions. At 52 and 53 the distal medians are 0.00000747 and 0.0000154 cm and the probabilities of reaching 1 cm are 0.00351 and 0.00320. The [field recheck](READINGS.md#rechecking-the-forecast-failures) retains both readings. The two sites change a [cross-survey conclusion](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) even though their complete thicknesses remain unknown.

## Release question fixed on 18 December 2026 UTC

Can we publish a qualified reconstruction of the opening fall at Main Crater? Use the existing [field decisions](../README.md), [signed comparison](../PROTOCOL.md) and [nine partitions](../validation-masks.csv) without changing sites, vent, criteria or masks. Start from `f8a75ce66628b250f79f56bb618107c5d55526d0`. The [candidate roster](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/field-candidates.json) records an earlier accelerated fit. The previous handover reports a successful packet check, but the packet and any earlier sensitivity outcomes are unavailable here. The previous field evidence, geometry, original estimates and earlier decisions are known. This is a development replication.

1. Replay the first tier with the reference backend at `e86ccf319455058f8f9499b52595e6a2e7630ddb`, the signed design with the specified engine. Check the ten runs before spending time on the second tier. Retain failures. Run the eight remaining contrasts if the first tier can be verified.
2. Run the current release independently with the accelerated backend, preserving the registered survey and the nine masks. The engine digest now covers revised coverage wording and will also cover relief for Alaska. Check that only presentation changed in the engine sources. Compare the principal quartile and median integrals with the reference. Investigate relative changes above 0.1% and any change of effective mode or numerical verdict. Repeat the same sensitivity tiers on the release backend and check the registered flags, interpreting discrepancies before use.
3. Publish the unit if the observations and reconstruction replay, documenting field conflicts and material sensitivity beside the volume. Separate field uncertainty from numerical failures. Withhold claims about unsupported regions or phases. In particular test the central disk against the evidence at the crater wall. For prediction, report the original scores and distinguish measured beds, ranges and threshold events. No test establishes the true volume or total 1931 fall.

## Numerical comparison

Each backend completed the ten first-tier and eight second-tier runs. Each run passed the regional, whole-Earth and both local integration checks. Both implementations returned the planned modes. Only the forced control and GVP use the polar continuation. All 54 map integrals agree across backends to relative differences below 3 × 10⁻¹³. The largest absolute discrepancy in the primary bearing shifts is below 3 × 10⁻¹² degrees. None of the review flags changed.

| Implementation | Integrals, moments, signatures and diagnostics | Paired comparisons | Quartiles and median at 102 locations per run |
|---|---|---|---|
| Signed reference | [Volumes](reference-volumes.csv) | [Changes](reference-changes.csv) | [Probes](reference-positions.csv) |
| Release with accelerated arithmetic | [Volumes](accelerated-volumes.csv) | [Changes](accelerated-changes.csv) | [Probes](accelerated-positions.csv) |

The 18 comparisons include the additional common-mode control for GVP. Each probe file has 1,836 rows. The largest relative difference among the location quantiles is below 7 × 10⁻¹². `primary_target` records the signed inventory status, including for probes whose interpretation has since changed. The [field supplement](READINGS.md) identifies those cases. The release uses the archived all-site posterior for the principal study row. The reference recomputes it from the survey.

## Replay

The [release question](https://github.com/siyulai21/tephra-fallout-isopachs/commit/9290f4a4) and [distance follow-up](https://github.com/siyulai21/tephra-fallout-isopachs/commit/7b9ed804) retain their original timing in Git. Use the [tested environment](../../../../requirements-tested.txt), one thread per process and a fresh directory. Run from the source root at `223748418dfdd6a92066a80de3eba708e3ca0be4` for the release engine and new diagnostics. The reference runner uses its own exported source. Its engine matches the baseline in the [protocol](../PROTOCOL.md). The release engine changes the coverage caption, relief renderer and Alaska inventory. The model and integration code are unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MPLBACKEND=Agg
d=$(mktemp -d)
case_dir=eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance
sha256sum -c data/audits/aniakchak-1931/prefit.sha256
python -m benchmarks.aniakchak_1931 --verify --sensitivity-dir "$d/variants"
mkdir "$d/ref"
git archive e86ccf319455058f8f9499b52595e6a2e7630ddb -- benchmarks src data/datasets.json \
    data/audits/aniakchak-1931 data/inputs/aniakchak-1931-t1-nicholson-2003-*.csv \
    data/sources/aniakchak-1931-t1 data/sources/spurr-1992/us_noaa_alaska.tif | tar -x -C "$d/ref"
packet="$PWD/$case_dir"
for tier in first all
do
    for check in '' --verify
    do
        (cd "$d/ref" && python -m benchmarks.aniakchak_1931_study --backend reference \
            --inputs "$d/variants" --output "$d/reference" --tier "$tier" $check) || exit 1
        python -m benchmarks.aniakchak_1931_study --backend accelerated --principal-packet "$packet" \
            --inputs "$d/variants" --output "$d/accelerated" --tier "$tier" $check || exit 1
    done
done
python -m benchmarks.aniakchak_1931_distance --output "$d/bands.csv"
python -m benchmarks.aniakchak_1931_draws --output "$d/draws.csv"
python -m benchmarks.aniakchak_1931_holdouts --output "$d/holdouts.csv"
python -m benchmarks.aniakchak_1931_distance_figure --output "$d/distance.png"
```

The figure reads the two published summary tables. Compare new outputs in scratch before replacing any table. Study files are the `all-*.csv` exports with the backend name in place of `all`. The [strict byte check and platform diagnostic](../README.md#replay) apply to the source rebuild. For a fresh independent calculation of the principal fit use `tephra-isopachs fit aniakchak-1931-t1 --numerics accelerated --output "$d/new-fit"` and `tephra-isopachs volumes aniakchak-1931-t1 --fit "$d/new-fit"`. Compare numeric fields and numerical checks as well as input and engine hashes. Archive identities can vary with the computing environment.

The [release tests](../../../../tests/test_aniakchak_1931_reconstruction.py) check a uniform 1 cm field against exact ring areas, the two omission orders, draw alignment, sample identities, partitions, run list, bearings and numerical agreement. The tests use the signed tables and archived forecasts. They cannot reproduce primary field evidence or independently validate the fitted volume.
