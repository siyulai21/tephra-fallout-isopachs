# Two field surveys of the Hōei fallout

The [full-sequence reference](../../vent-locations.md#fuji-hōei) is now Hōei crater 1. Craters 2 and 3 supplied the earlier fall. The measurements below are unchanged.

[30 new readings](tsuya.csv) · [Current section constraints](../../../inputs/fuji-1707-tsuya-reported.csv) · [Fitting input](../../../inputs/fuji-1707-tsuya-fitting.csv) · [Source hashes](tsuya-provenance.json) · [Case and holdouts](../../../../eruptions/fuji-1707/README.md)

This survey added **22 sections** before the [excavation revision](../excavations.md). Eight paired measurements supply local totals, one log supplies a range and thirteen incomplete records supply minima. None gives a new thickness for A alone. The previous [opening-fall review](../../fuji-hoei-revision/EVIDENCE.md) separated that question from the amount deposited over the full eruption.

## A measured pair or an unmeasured component

[H. Tsuya (1955), Bulletin of the Earthquake Research Institute 33, 341–383](https://doi.org/10.15083/0000034019), p. 360, describes the whitish acidic ejecta below basaltic ejecta in exposures. [Table II, pp. 362–363](https://repository.dl.itc.u-tokyo.ac.jp/record/34019/files/ji0333008.pdf#page=22), reports their thicknesses in centimetres. Use the two **thickness** columns and the corresponding station fractions in Fig. 4. The acidic layer includes pumice and obsidian. Neither lithology has a demonstrated one-to-one boundary with Miyaji's A–Q section scheme. Keep `TS_acidic` and `TS_basaltic` as local packages with [ambiguous attribution](#timing-of-the-two-packages). They contribute to the section inventory without training a particular A–Q map.

| Table II number | Lower acidic (cm) | Upper basaltic (cm) | Total used (cm) |
|---|---:|---:|---:|
| 3 | 10 | 800 | 810 |
| 10 | 6 | 250 | 256 |
| 11 | 10 | 300 | 310 |
| 14 | 5 | 200 | 205 |
| 15 | 5 | 100 | 105 |
| 20 | 3 | 100 | 103 |
| 25 | 10 | 150 | 160 |
| 27 | 5 | 100 | 105 |

Infer a complete *preserved local stack* where Tsuya measures both layers at the same exposure. The later layer rests on the earlier one and the author compares the pair with both-layer historical reports. Top preservation remains uncertain, especially at Subashiri (10). The parenthesized historical 400 cm may describe a different place or time. The 3–4 m report on p. 349 predates the end of fallout. Use the two field measurements once. Historical numbers at 14, 20 and 27 agree with the paired values within 5 cm.

At 4, 5, 7, 8, 12, 17–19, 24, 26 and 28, retain the upper layer only. At 18 the acidic symbol is doubtful (`x?`). At 6 the exceptional 100 cm is explicitly acidic on p. 364, with the basaltic layer unmeasured. Each quantified component is a measured bed and a minimum on the eruption. Do not infer a missing layer from a nearby section. For the separate survey fit the repository uses minima at their stated values. The primary section model keeps the open lower bounds.

The [full 33-record ledger](../../fuji-hoei-revision/tsuya-1955/survey.csv) retains the exclusions.

* 1 and 2 are different crater sites. Tsuya describes bombs and spatter near the craters, with highly variable cover at the knob (pp. 365–366). The 100 and 30 cm maximum clast sizes raise ballistic concerns. Neither thickness isolates airfall there.
* 9 has neither measurement. For 13 the table and Fig. 4 disagree by a factor of ten on acidic thickness. The zero for basaltic material does not resolve this.
* 16 at Ômika lies about 80 m from HO-029 at the same named locality. Hold the 200 cm single-component reading as a possible repeat despite the different depth.
* 21–23 and 29–33 are historical estimates without measured section pairs or sufficiently secure separate field locations. The mapped and historical numbers are never combined.

### Position and independence

The [registration](../../fuji-hoei-revision/tsuya-1955/README.md) ties the Fig. 4 frame and terrain to the GSI elevation mosaic. Use each fraction centre once for both entries. [Alternative fixes](../../fuji-hoei-revision/tsuya-1955/stations.csv) show that several hundred metres of uncertainty can matter. All depths come from printed station readings. The registration does not infer thickness from contours.

The closest earlier survey entries to accepted 6 and 20 are HO-088 (164 m) and HO-016 (149 m). At 6 the other reading concerns only a basal unit. At 20 the two reported packages differ (103 versus 68 cm) and the separate Midono log NK86 is 378 m away. No common station code, named profile or evidence of transcription links those cuts. Retain separate field visits with a joint omission test. All other new Tsuya positions are at least 258 m from the previous 140 fitted positions. [Cross-survey comparisons](../../fuji-hoei-revision/tsuya-1955/neighbours.csv) preserve closer picks outside that earlier fit.

## Southern flank

[Takada and Kobayashi (2007), Bulletin of the Geological Survey of Japan 57, 329–356](https://doi.org/10.9795/bullgsj.57.329), Figs. 1, 3 and 17, §§3.6, 3.13 and 3.15. The [eight-control registration](../../fuji-hoei-revision/southern-trenches/README.md) gives a maximum withheld error of 134 m. The [vertical readings](../../fuji-hoei-revision/southern-trenches/graphic-depths.csv) bracket contact and scale picks. They do not account for any loss of material.

* **GS-FJ-10, Azamitsuka.** The surviving edge in Fig. 17 (p. 348) spans 27 pixels at 146.33 px/m. Carry **16–21 cm** as the graphic range on the remnant and **≥16 cm** on the local fallout. Fig. 3 confirms the same profile. The channel cuts into the layer. Exclude its reworked fill. The text's 18 cm describes a clast diameter. The nearest earlier input, HO-061, lies 453 m away.
* **021124-02, Akatsuka.** The black to dark grey Ho scoria immediately below topsoil in §3.15 has a separate base above older material. Fig. 3 (p. 334) spans 25.5 pixels at 89.83 px/m, giving **24–32 cm**. Infer local completeness from both contacts. A repeated exposure remains possible. The AK1 and B105 comparisons at 316 and 320 m are outside the registration residuals and neither is an extra fitted reading here. HO-090 is 449 m away.
* GS-FJ-14 has dense glassy blocks larger than the measured scoria thickness. Keep this potential ballistic mixture outside the fit. GS-FJ-13 has scattered material only. The other profiles add no independent depth.

## Timing of the two packages

**29 December 2026.** The first few hours and the main explosive sequence can be distinguished in these exposures. Tsuya explicitly assigns the pumice and obsidian to the opening hours and the basaltic suite to the following sustained activity (pp. 355–356 and 365). Page 360 and Fig. 18 give the superposition. The [juvenile analyses](../../../sources/fuji-hoei-revision/tsuya-1955/juvenile.csv) support different eruptive products. SiO₂ is 63.84–63.93 wt% in obsidian, 67.22–68.25 in pumice and 51.09 in the 1707 basalt block (Tables IV and VII, pp. 369 and 376). These are reference samples. Table II does not supply chemistry for each numbered exposure.

[Miyaji et al. (2011), Japanese field account, pp. 221–222, §3 and Fig. 2](https://nihon-u.repo.nii.ac.jp/record/2003942/files/046_P219.pdf#page=3) put the white pumice of A at 10:00–11:30 on 16 December, B at 11:30–15:30 and C from 17:00. They describe a gradational A/B contact, proximal pumice and scoria interbeds in B, basaltic fragments in A and possible recycled A pumice in C and D. At Ichikizuka the time intervals give a useful sequence. Their exact boundaries need not be visible at another exposure.

* The lower deposit most plausibly covers A with a possible part or all of B. Tsuya's upper deposit may start within B or above it, then contain a local subset of the later scoria sequence. Exporting `A|A+B` would force whole units and allow an artificial choice for the shared contact. Keep the lithology labels with `ambiguous` and no enumerated alternatives. A measured lower package cannot train an A thickness on its own.
* Rechecked the eight pairs above against the Gothic and Roman thickness columns and the Table II key. Each pair shares one contact and one location. Mark all 16 beds by their respective windows. At 6 only the 100 cm opening bed is measured (p. 364 confirms the anomalous value). At 4, 5, 7, 8, 12, 17, 19, 24, 26 and 28 the `x` refers to the unmeasured opening bed. Apply the later window only to the measured upper bed there and at 18, where the lower symbol is doubtful. This gives **9 opening and 19 main-sequence readings**. The eight complete stacks and twelve partial stacks retain their original thickness constraints.
* Rechecked the regional map (Fig. 2, p. 354) and the parentheses in nos. 30–33 (p. 363). The old accounts at Ōiso (6–12 cm), Fujisawa (9–12 cm), Kawasaki (5 cm) and Tokyo (3 cm questioned) lack a keyed observation point or individual dated source there. A town label cannot establish a separate exposure at Fujisawa-Ōba or Hongō. Retain these figures in the historical ledger only. Do not use a contour crossing to locate a station.

The [fit before the vent revision](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0dd99a31d82778defa291fc28ceb9892b313878e/eruptions/fuji-1707/README.md) used all 163 section constraints. Changing the 28 assignments to ambiguous leaves the section operators unchanged. Single remains **0.31482 km³**, including 0.05824 extrapolated. Joint remains **1.49606 km³**, including 0.11301 unassigned and a 1.17904 km³ tail across layers. In spatial blocks and the outer quarter the mean absolute log errors remain 0.714 and 0.562 for Single, 0.725 and 0.655 for Joint (61 and 15 measurements). The 8 cm Single contour encloses 152 sections. The sharp proximal gradient remains unresolved at Shishiga-hana (156 cm modeled against 810 measured). At no. 18 the map gives only 26.6 cm against a minimum of 50.

## Results before the excavation revision

The primary single field moves from **0.2936 to 0.3308 km³**. Dropping both southern profiles gives 0.3378, dropping the Tsuya stations gives 0.2888 and dropping the close pair 6 and 20 gives 0.3303. The joint field moves from 1.531 to 1.658 km³, including 0.098 km³ unassigned. Offshore continuations of C and H remain weakly constrained. The section model predicts 123 cm at Shishiga-hana against the measured 810 cm, and 132 cm at Akatsuka against 24–32 cm. Individual measurements should be used for local depths.

Measured spatial block error drops from 0.758 to 0.750 and outer-quarter error from 0.615 to 0.502. Block error for ranges rises from 0.490 to 0.983 with just two eligible sections now. The holdout sets changed.

The separate source survey rises from 0.1936 to 0.2186 km³. At 1,440 bearings and 385 radii the same method gives 0.2185. Dropping 3, 10 or 18 individually gives 0.2167, 0.2175 or 0.2160. Substituting the historical 400 at 10 gives 0.2188. Shifting all 22 new positions 0.002° north or south gives 0.2186 or 0.2184. Omitting all thirteen new minima gives 0.2020.

## Search and replay

On 28 December 2026 UTC the review covered CiNii (宝永噴火, 宝永スコリア, 宝永火山灰, 御殿場 テフラ, 宝永 噴火 江戸, 山中湖 宝永), Crossref (Hoei Fuji fallout Tokyo historical 1707 tephra, Hoei Fuji tephra lake Yamanaka), the University of Tokyo repository, GSJ and JMA. Tarōbō V28 in the [JMA compilation](https://www.data.jma.go.jp/vois/data/tokyo/STOCK/kaisetsu/CCPVE/CORE/core_06.pdf#page=240) gives no separate primary thickness in the reworked top. The [Wakamiya Ōji excavation](https://doi.org/10.24484/sitereports.147905-130392) and [Edo first-day ash](https://doi.org/10.18940/kazan.47.3_87) remain leads. Bibliographic records alone could not establish a complete local depth. The earlier [lake and Hongo audit](README.md) supplies the basis for keeping those station decisions.

The Tsuya and southern-trench replays recover the station and contact ledgers. Run `python -m benchmarks.pacific_hoei_tsuya --verify`, `python -m benchmarks.pacific_hoei_southern --verify`, `python -m benchmarks.fuji_speedway --verify` and `python -m benchmarks.phase_sources --verify-companions` after restoring the archived inputs. The pre-Tsuya phase digest belongs to the previous Speedway edition.
