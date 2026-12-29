# Calbuco 2015 · which measurements describe primary fall?

## Local section coverage

**calbuco-2015** · Of the previously undecided sections, 167 were judged complete and 7 partial. Treat the V and R station inventories of the April deposit as whole local measurements or bounds. The seven open V minima, including Cz.9 and CAL028–030, allow for truncation. Keep their section coverage partial.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

**Historical control.** See the [256-site primary survey](../TEPU.md) for the current field, fit and scores.

**The corrected survey still has 205 sites. Two changed places.** Two documented upper bounds enter and two explicitly non-primary deposits leave. The [205-site reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/71b50ce8174ba52e5ce715d77f27aa432a4b377d/eruptions/calbuco-2015/README.md) estimates the combined airfall of 22–23 April. It cannot apportion the two pulses or remove all later ash, compaction, surface disturbance or lake focusing. The smaller 30 April event lies outside the target. Later measurements are imperfect proxies.

[Reported depths](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/calbuco-2015-primary-reported.csv) · [Fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/calbuco-2015-primary-fitting.csv) · [335 decisions](localities.csv) · [30 probes](archive-sites.json) · [Nearby pairs](near-pairs.csv) · [Coverage](coverage.csv) · [Source hashes](provenance.json) · [Control site atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/71b50ce8174ba52e5ce715d77f27aa432a4b377d/eruptions/calbuco-2015/observations/README.md)

## Which evidence changed the input?

**Contains data supplied by UKRI.** [BGS 114389, Open Government Licence and original files](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md) · [Van Eaton et al. (2016), §2, Table S3](https://doi.org/10.1002/2016GL068076) · [Mingari et al. (2023), POST_DATA, CC BY 4.0](https://doi.org/10.5281/zenodo.7259531) · [Other sources, licences and tables](../../../sources/calbuco-2015/README.md)

Start with the [first survey](../README.md). Keep its coordinates and crosswalk. All 163 Van Eaton IDs agree after trimming, and position matching independently recovers the same rows within 0.71 m. Here S is the original Table S3, column D in **cm**. L is CalbucoMapLocs, columns D–F in **mm** except where the text gives another unit. D describes original thickness, E and F preserved thickness. The ledger's `source_value_cm` preserves the numeric feed. The decision and `value_cm` give the interpretation, with `upper_cm` for ranges. Ranges describe one report, not two sites. [Workbook audit and crosswalk](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/README.md)

| Evidence | Decision for the primary fit |
|---|---|
| S11, 19–23, 27, 32, 48, 53 | **Adopt** all ten strict signs. Cz.9, Cz.n.a.2, CAL039 and CAL044 give minima. Cz.17, Cz.19, Cz.n.a.1 and CAL022 give upper limits, as do the reinstated Cz.18 and CAL002. The numeric compiler's ambiguity screen cannot reverse the signs. |
| S30 and 96, L21 and 88 | **Exclude** CAL020 and CAL087. Both F cells identify non-primary material. Retain the locations as probes. No separable thickness or safe bound survives. |
| S29, L7 and S42, L33 | **Provisional.** At CAL006 use the local <1 mm separately from accumulation to 2–3 mm. At CAL032 the only report is accumulated ash. Keep 5–10 mm since primary origin remains possible. The 8 mm number fits inside. Neither imposes a physical ceiling on original fall. |
| S38–40, L29–31 | **Provisional.** CAL028–030 give > before 0.1–0.3, 0.1–0.4 and 0.1–0.5 cm. The sign could open the left endpoint or qualify a range of possible lower thresholds. Keep the common 0.1 cm floor only. The L depth fields are blank. A legend or field sheet could change this choice. |
| S61, L53 | **Adopt** a tentative 1 mm at CAL052. The printed point agrees with the companion. Drop the unsupported feed endpoint of 2 mm. |
| S100, L94, CalbucoMapDistalGS row 53 | **Provisional.** CAL093 has exactly matching coordinates. Prefer the explicit 11–12 mm in F with E at 12 mm. A conversion error could explain S and the derived feed at 0.11–0.12 cm. Either source could be wrong. Count one interval, keep the other as an alternative and seek a log or correction. |
| S82–88, L74–80 | **Provisional.** Keep the seven nominal 0.5 mm reports at CAL073–079. A questioned <1 mm note might explain midpoint coding. There is no recovered rule. S158 and L133 give the same scalar without that note, so a general recoding would be unsafe. |
| S116, L113 | **Retain** 7–8 cm at CAL112. The stated original 10 cm is relevant but the estimation procedure is unknown. Test it separately. The two nearby suffixed IDs are distinct. |

Keep parenthetic maxima at CAL034–035 as alternatives, flag tentative depths, uncertain ash identity and possible grain contamination. Do not infer depth changes from a grain remark. Maintain the [trace, zero, lake and duplicate decisions](../README.md). Neither the four S zeros nor other survey trace codes supply a calibrated threshold. The remaining 49 accepted observations come from outside this feed. All 205 positions are distinct. The north, northeast and east sectors now contain 27, 159 and 19. The 239° gap remains.

The [public convention](../../../../docs/methods/reported-minimum-fitting.md) fits the four printed minima and three inferred minima at face value, and scores held-out minima separately as exceedances. Seven upper limits enter as censored observations, alongside 137 measurements or estimates and 54 ranges. Strict signs remain in the source record. Bound endpoints on the figures use the general limit symbols.

## Independent reading and contrary evidence

On 18 December 2026 UTC a fresh reader received the [reading guide at 386a8fb7](https://github.com/siyulai21/tephra-fallout-isopachs/blob/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/docs/research/REVIEW.md) and the two authenticated OGL workbooks. The request covered combined primary thickness, signs, units and deposit identity at every row. It highlighted Cz. and CAL006, 020, 028–032, 052, 073–079, 087, 093 and 112 without supplying prior interpretations or outcomes. Before inspecting the tables the reader specified direct text or consistent units at a unique matching station, exact conversion and explicit unresolved cases. The director knew earlier work. This checks transcription and interpretation on shared sources. It supplies no new validation data.

The independent XML transcription counted 91 positive points, 55 intervals, six upper and four lower limits, four zeros and three mixed signs. I checked all 163 IDs and depth strings and columns D–F and M on all 115 name matches, including 20 after removing AA-. The reader required coordinate agreement at five decimals and left AA-0 as a position-only candidate. Our earlier 116th link is this same pair of zeros, with no effect. The 61 grain records repeat location entries. The reader agreed on the exclusions, preferred the larger CAL093 preserved range with reservations, called CAL006 a candidate background bound, left the mixed signs conditional and distinguished 100 mm original from 70–80 mm preserved at CAL112. The provisional choices above are the director's. No other unmatched companion entry supplied a secure additional depth.

A second search in English and Spanish used Calbuco, localities, IDs, survey dates, coordinates, team, grants, preservation and repeat measurements. [Universidad Austral de Chile, 1 September 2015](https://diario.uach.cl/investigadora-de-oxford-visit-los-faldeos-del-volcn-calbuco/) describes a three-pulse survey and preliminary regional figures up to about 12 mm around Junín de los Andes and below 5 mm at San Martín. No station, date or surface links those values to CAL093 or CAL032. Decline to transfer them. No matching repeat or reporting key surfaced. Direct access to one CONICET repository was blocked. Reopen with dated logs, photographs, a field key or erratum. [Earlier searches](../SEARCH_AND_GAPS.md)

## What mattered most?

[Plan fixed before these fits](PLAN.md) · [All 16 fits and numerical diagnostics](sensitivity.csv) · [Median thicknesses in cm at the same 207 locations](medians-cm.csv)

| Change | Median-map integral, km³ | Change from indicated comparison |
|---|---:|---:|
| First edition | 0.59282 | baseline |
| Ten clear signs including two restored stations | 0.58562 | −1.21% from first |
| Remove only CAL020 | 0.58541 | −0.036% from signed |
| Remove only CAL087 | 0.58601 | +0.065% from signed |
| Remove both | 0.58566 | +0.006% from signed |
| **Primary edition** with remaining source choices | **0.56854** | **−4.09% from first** |
| Restore CAL006 range / omit | 0.58388 / 0.57215 | +2.70% / +0.63% from primary |
| Restore CAL028–030 ranges / omit | 0.57133 / 0.57302 | +0.49% / +0.79% |
| Restore CAL093 small range / omit | 0.56754 / 0.56838 | −0.18% / −0.03% |
| Restore CAL052 range / omit CAL032, separately | 0.56885 / 0.56883 | +0.05% / +0.05% |
| Treat CAL073–079 as <1 mm | 0.55137 | −3.02% |
| Substitute CAL112 original estimate | 0.56931 | +0.14% |

All rows below the primary fit vary one decision against that edition. Do not add the effects. All passed the regional and numerical integration checks. The common reference uses two quadratures, with 20 radial nodes and 144 bearings per band in the finer one. The published grid has its own small discretization difference. Each fit resolves to the same crosswind continuation. These tests use minima at face value. The [earlier experiments with signs](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/README.md) also studied a censored-minimum alternative.

About **half the decrease** from first to primary occurs outside the last fitted equal-area radius (509.31 km), from 0.24205 to 0.22992 km³. The area inside 30 km gains about 0.00135 km³. Neither the 10% volume nor the factor-of-two local screening threshold was crossed. The largest local shift between editions is at CAL002, from 0.0142 to 0.0099 cm, both compatible with <1 cm. Returning only CAL006 to the feed range raises the median there by 35%. At CAL093 the smooth median is 0.309 cm in the primary fit and 0.306 cm under the smaller reading. Neither is close to its corresponding observed range. Smoothing cannot adjudicate the units.

**Where to look next.** A field convention for the seven questioned dustings and a photograph of undisturbed cover at CAL006 would be more useful for this volume than a further numerical comparison of the two CAL093 scales. The turnover of two sites barely changes the integral. It still matters which surface was measured.

## Did the forecasts improve?

[Measured sites in common](matched.csv) · [Individual range comparisons](intervals.csv) · [Field scores for every eruption](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/field-validation.csv) · [Current held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/heldout.csv.gz)

**The geographic score improved on shared targets, but the reported coverage gain mostly reflects reclassification.** I refitted both surveys on the same reference engine. The original posterior, geographic and other partitions, predictions after decompression and volume calculations reproduced the prior release exactly. Match by evidence ID, coordinates and observed point depth, excluding minima on both sides. With equal weight for each of 136 common readings, mean negative log score fell from 1.507 to 1.432 nats and coverage at 95% rose from 133 to 134. DB290415-3 moved inside, R-C29 and R-C35 stayed outside. Of the old eight misses, five were actually signed observations. In the revised edition the 137th point is the tentative CAL052. The [case table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/calbuco-2015/README.md#volumes-and-geographic-prediction) gives blocks equal weight.

One shared site, CAL040, changed geographic block from 3 to 2. Cz.18 replaced CAL042 among the distal tests. The training sets differ. Geographic forecasts give only 1.6% probability to the observed >3 cm at Cz.9, compared with >99% at each of the three weak inferred floors. The [main lobe omission](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/eruptions/calbuco-2015/README.md#what-happens-without-the-main-lobe) still fails badly. These are development results. They cannot validate the transcription, resolve selection or calibrate volume uncertainty independently.

**A catalogue result reversed.** Exploratory check after updating the [paired comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#does-one-eruption-change-the-comparison). Without Pinatubo the average distal minus geographic negative log score for ranges changed from −0.00503 to +0.00576 nats. The other 75 pairs contribute −3.08563 nats in total. At Calbuco, the 17 unchanged intervals rose from +2.26438 to +3.61524. Reclassifying CAL006 and CAL052 removed another +0.34819, opposing the change. The previous comparison had 94 pairs and the new one 92. At the same 92 targets the old sum was −0.82126 and the new sum +0.52961. Sixteen Calbuco pairs share geographic block 3. Either CAL067 (+0.57050) or Cz.n.a.5 (+0.55897) alone outweighs the net difference. Treat this as a near tie. A separate reader recomputed it from archived scores and station rows. An independent table join by ID, position and both endpoints reproduced the totals. No refit omitted Pinatubo or those individual sites for this calculation.

## How precise is the volume interval?

[Order statistics](precision.csv) · [Simulation assumptions and proof](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) · [Whole-deposit draws](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/calbuco-2015/results/wrapped-angular-covariance/earth-integrals.json)

The conditional 95% volume interval changed from 0.373–3.224 to 0.357–3.494 km³. Both runs stopped at 1,024 draws per population. The two new upper endpoints differ by 11.5% of the pooled endpoint. In an exploratory check, ranks 1,973 and 2,019 of 2,048 bracket the simulated 97.5th percentile at 2.84–4.28 km³ in the first edition and 2.85–4.72 in the primary edition. The calculation allows 5% simultaneous error over three quantiles, two fixed fits and five possible budgets. It assumes independent draws with the target average distribution, conditional on the fitted populations and numerical grid. The simulation uncertainty alone leaves the direction of change unresolved. These ranges describe numerical precision, not further limits on physical fallout.

## Replay

Use the [tested packages](../../../../requirements-tested.txt) and the repository root. The first four checks need no external downloads. The [workbook replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md) checks source identities. With authorized copies add `--workbooks "$WORKBOOKS"` to the ledger check. The 16 comparison fits and two full releases below need fresh scratch space. Their input revision is [acd9e63e](https://github.com/siyulai21/tephra-fallout-isopachs/tree/acd9e63ebb1c7734be5b92525c2ae3f5a648d259/data/inputs), following [design 2779650e](PLAN.md). Use the current comparison program.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.wrapped_angular.calibration_calbuco_study --verify
python -m benchmarks.andes_calbuco_primary --verify
python -m benchmarks.andes_calbuco_comparison --verify
python -m pytest -q tests/test_andes_calbuco_primary.py
d=$(mktemp -d)
tephra-isopachs fit --model wrapped-angular-covariance data/replay/calbuco-2015-two-pulses-observations.csv --output "$d/control"
tephra-isopachs fit --model wrapped-angular-covariance calbuco-2015 --output "$d/primary"
python -m benchmarks.andes_calbuco_comparison --fit "$d/arms"
~~~

The following rebuilds the five comparison tables in this directory. Run in a disposable copy and compare before accepting differences. `--verify` checks arm identity, input hashes, diagnostics and table consistency. It does not rerun a model.

~~~sh
python -m benchmarks.andes_calbuco_comparison --summarize "$d/arms"
python -m benchmarks.andes_calbuco_comparison --matched "$d/control" "$d/primary"
python -m benchmarks.wrapped_angular.field_validation --paired
~~~

[First survey and older sensitivity replay](../SENSITIVITY.md) · [Current inverse-distance comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/additional/calbuco-2015-337d8d3a0568/scores.csv) · [Evidence changes and contributions](../../../../CONTRIBUTING.md)

## Phase evidence at the 205 stations

The [current primary survey](../TEPU.md) adds five June logs and the Tepu T5 tree.
[Romero et al. (2023)](https://doi.org/10.5027/andgeoV50n3-3650), Fig. 2 on p. 324,
Fig. 9B on p. 335 and the section on p. 336 give the position and two beds. The new CSV distinguishes
original and preserved thickness in the paired workbooks. It uses a 7 cm
minimum for the full airfall at CAL112. This earlier 205-site edition retains
the 7–8 cm interval on the surviving bed.

At these 205 locations the [register](../../../inputs/calbuco-2015-phases.csv)
keeps 137 measurements, 54 ranges, seven minima and seven ceilings.
The target remains 22–23 April. [Romero et al. (2016)](https://doi.org/10.1016/j.jvolgeores.2016.02.027)
describe a smaller southeast-directed pulse on 30 April (§2). The reviewed
tables yield no separately tied 30 April depth. Later sampling alone cannot
separate that contribution. No third-pulse absence is inferred.

**Two pulses in a single reading.** DF07 has the full 19 cm sequence
(Fig. 3B–B′ and §4.1). Keep A and B including the internal B1 in P1 and
C and D in P2 following §4. The 0.5 cm B1 is already inside the total.
The [five newly located logs](../TEPU.md#five-field-sections-from-the-june-transects)
use approximate positions from Fig. 1B in the 211-site edition. Fig. 3 places DF05
at 14 km and Table 2 gives 15 km. Neither a nearby
Reckziegel station nor similar thickness establishes a match. The
[Chilean thesis](https://repositorio.uchile.cl/handle/2250/142799) remains
a lead for KAL locations. The repository returned an access verification
page in place of the thesis file.

**Six complete cores.** [McNamara et al. (2019), pp. 3, 5–8, Table 1 and
Figs. 2–4](https://doi.org/10.1007/s00445-019-1270-4) identify both
contacts at LQ02 and LQ03, with lake sediment capping the ash and a sharp
base visible on subsampling. Both contain unit 0 (P1) and units 1–3 (P2).
Keep the tabulated 13 cm in each core, with approximately 12 cm in the
text. The A–G columns are subsamples. Their boundaries need not follow
eruptive contacts. At LPT01, LPT05, LPT06 and TLS03 both sediment contacts
are clear but no secure pulse partition follows. Keep these beds
undifferentiated. Exclude the two river-influenced cores, the disputed
EN02 location and the unregistered KAL-26 tie as in the [earlier review](../README.md).

**Original and preserved totals.** Contains data supplied by UKRI.
Cross-check [BGS 114389](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md)
Table S3 against CalbucoMapLocs D (original total in mm), E–F
(preserved thickness and notes), matching the site and coordinates.
At rows 24–26, 114–115, 121–127, 129–133 and 135–141 the original
total agrees with the retained value or range and its notes. These 24
local totals include LB230415-6. Row 133 gives 0.5 mm in both D and E
with no question in F. S3 D158 gives 0.05 cm. The questioned limits at
CAL073–079 do not transfer here. All 24 retain unknown pulse shares.
Keep the preserved 7–8 cm at CAL112 partial against the original
10 cm. Neither of its neighbours supplies that difference.

The remaining 173 stations lack evidence of both boundaries or an
unambiguous original total. These include preserved depths without
original estimates, land comparisons lacking an exposure description
and point reports in the [source review](../SEARCH_AND_GAPS.md).
A strict inequality describes the observation, without proving erosion,
full recovery or membership of a specific pulse.

[BGS 114389](https://webservices.bgs.ac.uk/accessions/item/114389) also asks whether the two grain-size modes reflect two phases at CAL094 (21.9 and 83.7 µm) and CAL095 (18.2 and 106.9 µm). CalbucoMapLocs K–M95–96 and CalbucoMapDistalGS I–K54–55 are copies. No contact or component thickness follows from that question. Keep the 6 July preserved intervals of 0.9–1.5 and 0.5–0.6 cm in S3 D101–102 undifferentiated.
