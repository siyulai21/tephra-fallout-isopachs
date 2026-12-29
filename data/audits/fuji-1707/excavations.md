# Hōei fallout in two excavations

[Field decisions](excavations.csv) · [Field survey and review of 28 package assignments](speedway/tsuya.md#timing-of-the-two-packages) · [Hongō site registration](../fuji-hoei-revision/hongo-2002/README.md)

The ledger adds one partial section and revises the location of two intervals in one earlier section. Replace by evidence ID. No extra measurement enters at Hongō.

## Tatsumichi, 立道遺跡, TAT15-II

[木崎道昭 and 藤根久, Shizuoka Prefectural Archaeological Center 48 (2015)](https://doi.org/10.24484/sitereports.21639), [p. 20, ch. 4 §1](https://sitereports.nabunken.go.jp/files/attach/29/29795/21639_1_%E7%AB%8B%E9%81%93%E9%81%BA%E8%B7%A1.pdf#page=28). The investigators interpret the western deposit as primary. The thickest surviving layer outside root holes and similar hollows measures **about 42 cm**. They consider loss from the top possible. Treat 42 cm as an approximate lower limit at the observed maximum within this excavation. The exact cut is unspecified. Neither the area average nor an upper bound on initial accumulation follows. Omit this section to test the dependence on a selected maximum. The 50–100 cm expectation in Fig. 11 is regional.

* Pages 8–10 describe cultivated ground and fill above layer II. Lower II-2 has scattered basal pumice, upper II-1 darker scoria. Millimetre values are particle diameters. The west-wall samples in the appendix (pp. 22–25) correlate 1 with Ho-IV, 2 with Ho-I to II and 5 with Ho-II. These are sample assignments without separate bed depths at the maximum. Use one unresolved Ho package. Exclude older soil samples 3, 4 and 6, the disturbed east, and possible secondary blocks at SD01.
* Pages 10–12 identify candidate ash at three of 17 trial pits. TP09 lies inside the main excavation. TP04 and TP10 have no separate numerical thickness in the text. The other 14 supply no calibrated upper bound. Fig. 6 may allow separate checks if the original plate becomes available.
* Use the report abstract for the 342 m² main excavation in 2014, within the wider 2013 survey. Convert 138°55′6″ E and 35°18′22″ N by degrees + minutes/60 + seconds/3600. The preface specifies a world datum and grid VIII. Interpreting grid origin (0,A) as 38,020 m east and −76,910 m north under JGD2011 (EPSG 6676 to 4326, longitude first) gives 138.9180863°, 35.3060291°, 24 m from the abstract. Reversing the pair gives 137.64323°, 36.33960°. Keep the printed locality as proxy. The nearest of the 162 earlier stations, GS732-011202-2 in the same district, lies 544 m away on WGS84. Its earlier 74 cm pit and this construction excavation have different field histories and locations.

## University of Tokyo, HO-072

[Hara, Fujii, Komatsu, Horiuchi and Miyaji, OA1, pp. 20–21](https://www.jssscp.org/files/abstract/30_oral.pdf#page=2) identify the 2002 Pharmacy excavation and about **2 cm** of natural fall, buried a metre below today's surface. Fill sealed the old ground after fallout. Glass analyses distinguish the fine basal material from the overlying dark ash. Their Fig. 3 gives grain sizes. The Toyoda family sample is a comparison, and the neighbouring estate's first-day diary describes a different place and interval.

[Cabinet Office report on the 1707 eruption, ch. 2 §3(2), p. 62](https://www.bousai.go.jp/kyoiku/kyokun/kyoukunnokeishou/rep/1707_houei_fujisan_funka/pdf/1707-houei-fujisanFUNKA_06_chap2.pdf#page=34) assigns both the 0.2 cm basal ash and about 2 cm total to this same Pharmacy excavation. It identifies four units corresponding to Ho-I through IV, over the 1703 burn surface or loam above it. This provides the missing link between the excavation and the two readings later given by [Magill et al., p. 4](https://doi.org/10.1007/s00445-015-0967-2). Keep 0.2 cm and the rounded difference of 1.8 cm once. The local record spans the eruption.

Magill identifies A. The Cabinet Office assigns the basal bed to Ho-I, encompassing A and B. Hara and colleagues infer early fallout over the first two days for the pale ash from its composition, without resolving an A/B contact. Retain `A|A+B` as alternatives. The disjoint `post_basal` remainder represents Ho-II to IV in the second interpretation and may also contain B in the first. Mark both assignments ambiguous. No separate thickness follows for any of the upper three units.

Replace the KML campus locator (139.76639°, 35.71071°) near Ward A with the [YGS02 hatch midpoint](../fuji-hoei-revision/hongo-2002/positions.csv), 278 m away. Use the existing projected midpoint of the northwest and southeast patches in Annual 4, Fig. 19. Their centres are 27 m apart. The sampled patch remains unknown. The 2004 follow-up failed to confirm the layer. Hospital path ash was deliberately placed. Preserve the original KML location for replay and test it as the location alternative.

## Search and reproducibility

On 29 December 2026 UTC searches of Nara excavation reports, CiNii, university repositories and the Cabinet Office used 宝永スコリア 層厚 遺跡, 御殿場 発掘, 若宮大路 火山灰, 宝永火山灰 厚さ 江戸, 薬学部 藤井 and 赤山陣屋. The [Kamakura record](https://heritagemap.nabunken.go.jp/statistic/171823-%E8%8B%A5%E5%AE%AE%E5%A4%A7%E8%B7%AF%E5%91%A8%E8%BE%BA%E9%81%BA%E8%B7%A1%E7%BE%A4.html) gives presence only. [Tokyo Station, Yaesu north, pp. 102–103](https://toyo.repo.nii.ac.jp/record/2567/files/shizenkagakuhen53_099-125_OCR.pdf#page=5) shows 100 cm for composite layer 0 including gravel and topsoil. The scoria S-25 lacks a separate depth. Cabinet Office pp. 62–63 describe a disturbed ≤1 cm remnant at Akayama moat and up to 2.5 m around the collapsed Nagasaka house. Disturbance, roof shedding and differing spatial support prevent local primary limits. [Appendix 2, pp. 177–178](https://www.bousai.go.jp/kyoiku/kyokun/kyoukunnokeishou/rep/1707_houei_fujisan_funka/pdf/1707-houei-fujisanFUNKA_11_shiryo.pdf) repeats village estimates for HO-124–127. The entries do not identify phase D or additional exposures.

SHA-256 values apply to public source files except where specified. Direct Nara access returned HTTP 503. The indexed original report supplied the text, including the abstract and full paragraph. For the Tatsumichi text check, take the paragraph on p. 20 under ch. 4 heading 1, excluding headings, apply Unicode NFKC, remove all whitespace, encode UTF-8 without a trailing newline (749 bytes). No scans or extracts are distributed.

| Source | SHA-256 |
|---|---|
| Tatsumichi p. 20 paragraph only | `748ccd916c9e8ba8b7900b2e4822d3412e565ac4ecfc6df33ab43605eb9725e3` |
| Cabinet Office ch. 2 | `d4fb8932e4618da2f450f491c4bb7a51e8c33fa13bcefe63aceca1039306d217` |
| Cabinet Office appendix | `f5d3e8de8ca8c37b8e6a1ed68736b09ab68f983ac4e29fc2a32b2747011e29bf` |
| Hongō positions CSV | `a856ae42ee1070d828be3a9a5a68e6eef090fdc2f31003baf44c71ce5ece31b4` |
| Yaesu north | `85445b372dfa68b2cf7c8a32c47c780bfa13741644b23512e50e514a865b66a4` |
| Hara et al., oral abstracts volume | `03d4d521e698294c6cbf4816c6df779c10bcfb750a042c425c7e2f2ff960c65f` |

## Independent position and correlation tests

With the two complementary Hongō beds and the new minimum, the primary whole-section SPS fit gives **0.31482 km³**. Omitting Tatsumichi gives 0.31120. Omitting Hongō gives 0.31380. Moving both Hongō intervals together to the earlier point gives 0.31483. The campus prediction is about 0.05 cm at the new location against 2 cm reported. A location refinement of this size cannot resolve that discrepancy.

Keeping the new point and restoring the earlier phase labels leaves the single field unchanged and shifts the joint estimate from 1.49606 to 1.49897 km³. Both readings still sum to one local total. The upper package covers all material above the 2 mm bed under either interpretation of that basal interval.

[Earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/fuji-1707-phases.csv) · [Earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/fuji-1707-tsuya-reported.csv) · [Earlier fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/fuji-1707-tsuya-fitting.csv)
