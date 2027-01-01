# Hōei fallout in historical records and excavations

## Subashiri trail and connector road · 1 January 2027

[Koyama (1998), pp. 351–354, Figs. 2–3](https://www.jstage.jst.go.jp/article/kazan/43/5/43_KJ00001052598/_pdf#page=4) · [All ten columns](koyama.csv) · [Observations](excavations.csv) · [Source hashes](speedway/tsuya-provenance.json)

Five exposures have the pale basal pumice and faintly stratified dark scoria described on p. 352. Three reach the ground surface. Two supply minima. The preceding register at `2f5dbc4a164c84f356adad6b1036816624d5dc3a` (phase SHA-256 `f04abb15844ee01f31323dc4c473d80f48350370eff575c8beebdc4416b6eda4`) had 252 sections. The revised survey has 257, comprising 25 measurements, 25 intervals and 207 minima. There are 615 component records, 270 at 96 complete sections and 345 at 161 partial sections.

| Fig. 3 locality | Basal cm | Dark cm | Combined cm | Field check |
|---|---:|---:|---:|---|
| 17, trail entrance | 15 | ≥110 | ≥125 | The top 46 pixels contain the dash and block pattern for lahar. Stop at the lower contact of that cover, below both bands. Erosion is possible. |
| 12, below fifth station | 15 | 179 | 194 | Ground surface, basal pumice over loam and two older scorias. |
| 11, Ōmuro Sengen shrine | 15 | 133 | 148 | Distinct cut over lava. Surface drawn. |
| 77, upper connector | 9 | 137 | 146 | Both contacts drawn. The thick dark bed below the loam belongs to an earlier eruption. |
| 58, lower connector | 7 | ≥32 | ≥39 | Wavy open top without ground symbol. Read the shortest exposed span near x = 541. A centre pick at x = 565 would give about 46 cm combined. |

Koyama's **150–200 cm** on p. 351 summarizes the fifth station area. It agrees approximately with 12 and 11. Including the lahar at 17 gives about 185 cm, within that range, but the legend separates it from primary fallout. The [earlier SU-6 comparison](../fuji-su-6/README.md) used the full cover to distinguish this section. The complete classifications here concern the preserved local stack. Test opening the three surface sections as minima because p. 351 describes erosion on these slopes.

The basal symbol marks pumice, described as greyish white and abundant near the base. [Miyaji et al. (2011), pp. 221–222](https://nihon-u.repo.nii.ac.jp/record/2003942/files/046_P219.pdf#page=3) describe a gradational A/B boundary and mixed pumice and scoria in B. Use the same alternatives A, B or A+B as for pale pumice at GSJ 020804-2 and -5. This assumes a whole opening bed can represent the visible package. The graphic alone cannot exclude a contact inside B. Keep the overlying scoria separate and ambiguous. It can include the late part of B and an unresolved set of subsequent units. Test omitting these five sites and the three trail sites as a group. The scoria measurements do not train a named phase.

**Identity checks.** The ledger gives WGS84 distances to the nearest of the 252 earlier positions. HO-069 at 143 m from 17 gives only 3 cm of A. GSJ 732 Table 3, 020804-5 B5, 193 m away, has only 10 cm of pumice above soil. Sheet 020804-1 B5:B8 has 60 cm including 9 cm of pale pumice and three scoria beds. Neither matches the complete logged succession at 17. At 12 the closest MY84-B025 has only A (20 cm), and HO-001 at 296 m has a 149.5 cm partial sum. At 11, TS55-07 lies 110 m away but the 200 cm basaltic layer alone exceeds the entire shrine stack. None shares a field key or matching log. Keep separate with positional uncertainty. Both road cuts are more than 1.29 km from previous sites and approximately 740 m apart, at 1,420 and 1,320 m elevation. Do not import the 340 cm from 090913-2 or the 130 cm of Yu-2 at 58.

No Hōei is drawn at 67, 64, 42 or 36. At 28 the author explicitly reports it missing. There is no detection threshold or proof of retention. The 150 cm at 28 and open bases at 71 and 75 refer to older scoria. The lava at 37, 41, 74, 92 and 94, the northwestern sections and unkeyed dots in Fig. 2 supply no Hōei depth.

### Checking the figures

I checked the text, profiles, GSJ workbooks and station comparisons before scaling. No station table with individual Hōei depths or surveyed fixes was found. Reuse [Fig. 2 controls and registration](../fuji-su-7/README.md#reading-sb-a-by-locality), after checking each symbol against the original. The 5 km bar spans 254.5 pixels. In EPSG 6676, (x,y) = (0.0509 E − 680.7410136, −0.0509 N − 2887.9288081). The greatest withheld error is 437 m. The eastern cuts lie beyond the controls. Geographic precision is for replay.

Use the linked private replay for the numbered map and site enlargements. Keep copyrighted images local. For Fig. 3 on PDF page 5, use its `columns.png` (3 pixels per point, crop 81, 60, 418, 490). The 2, 1 and 0 m ticks are at y = 1077, 1155 and 1233. I checked line centres visually and with horizontal intensity profiles at the listed column centres. Measure downwards from the top left. Round each component to the nearest cm and add once. Low and High vary the two outer picks by one pixel each and use scale lengths 158 and 154, respectively, rounding outwards. These describe reading sensitivity on the visible span alone. No observation error or finite ceiling on an incomplete deposit follows.

Run after [the SU-7 replay](../fuji-su-7/check_maps.py) from the project root to label the profiles and save unmarked details.

```python
import csv
from pathlib import Path
from PIL import Image, ImageDraw

out = Path("/tmp/su7-review")
base = Image.open(out / "columns.png").convert("RGB")
marked = base.copy()
ink = ImageDraw.Draw(marked)
with open("data/audits/fuji-1707/koyama.csv", encoding="utf8") as stream:
    for row in csv.DictReader(stream):
        x = int(row["Column_x"])
        loc = row["Loc"]
        if row["SectionID"]:
            t, c, b = (float(row[k]) for k in ("Top_y", "Contact_y", "Base_y"))
            assert round((b-c)*200/156) == int(row["Pumice_cm"])
            assert round((c-t)*200/156) == int(row["Scoria_cm"])
            for y in (t, c, b):
                ink.line((x-46, y, x+46, y), "red", 1)
        else:
            t, b = 134, 360
        ink.text((x-12, t-18), loc, fill="blue", stroke_width=1, stroke_fill="white")
        clip = base.crop((x-58, int(t)-60, x+58, int(b)+36))
        clip.resize((clip.width*4, clip.height*4)).save(out / f"Ho-{loc}.png")
marked.save(out / "Ho-columns.png")
```

**Other searches.** CiNii searches included 須走口馬返, 富士山 山中林道, 富士山 小富士林道, 宝永スコリア 発掘調査, 宝永テフラ ボーリング and 宝永噴火 古文書. Crossref searches included Subashiriguchi, Takamarubi, Lake Yamanaka, Hoei 1707, thickness, scoria and measured ash fall. [Yamamoto et al. (2016), stops 1–2](https://doi.org/10.5575/geosoc.2016.0036) describe crater pumice and the Tarōbō cover over older scorias, with older exposures increasingly buried by slush flows. Neither stop supplies another width. [Hattori and Nakanishi, Tozan-Hongu-Ki](https://doi.org/10.4294/zisin.2017-17) yielded no identified section depth. The Iisaku record (10.4294/zisin.2017-6), Wakamiya Ōji no. 242 (10.24484/sitereports.147905) and Araku (10.24484/sitereports.21786) returned server errors. A measured primary contact at any of these localities would warrant reopening the comparison.

## Named village depths · 30 December 2026

The [second village review](village-returns.md#named-villages-without-a-terminal-date) adds 42 partial sections. Of 605 phase rows at 252 sections, 341 rows belong to the 159 partial sections. The survey has 22 measurements, 25 intervals and 205 minima. The cited accounts give no new phase contacts.

## Village returns and the Kobune collector · 30 December 2026

The [village audit](village-returns.md) adds 41 localities in Shizuoka and Kanagawa. That register had 563 rows in 210 sections, 93 complete and 117 partial. The survey has 22 point estimates, 25 intervals and 163 minima. The counts below refer to previous editions.

## Five villages and a Tokyo temple · 30 December 2026

The [field ledger](excavations.csv) adds six partial accumulations under IDs CD06-140 to CD06-155. The [phase register](../../inputs/fuji-1707-phases.csv) has 522 rows in 169 sections. The 63 complete sections are unchanged. The [survey](../../inputs/fuji-1707-tsuya-reported.csv) now has 152 minima, 16 measurements and one interval. Historical accounts lack an A–Q contact and a secure final thickness. Use only the low end of the reported amount in the eruption survey. A local range in the register describes the reports, including possible variation between fields. It cannot cap the final fall.

[Central Disaster Management Council, Japan, March 2006, 富士山宝永噴火, appendix 2, p. 181](https://www.bousai.go.jp/kyoiku/kyokun/kyoukunnokeishou/rep/1707_houei_fujisan_funka/pdf/1707-houei-fujisanFUNKA_11_shiryo.pdf#page=11) compiles deposit depths from old documents. Checked the original page image, Japanese numerals, conversion columns, attribution and adjoining entries. This is a published transcription. The underlying family and village manuscripts were not inspected. Follow the appendix's rounded convention of 30 cm per shaku, 3 per sun and 0.3 per bu. The [chronology, p. 186](https://www.bousai.go.jp/kyoiku/kyokun/kyoukunnokeishou/rep/1707_houei_fujisan_funka/pdf/1707-houei-fujisanFUNKA_12_sheet.pdf) spans lunar month 11 day 23 through month 12 day 9. A dated account can stop before the eruption ended.

| No. | Reading | Interpretation at the locality proxy |
|---|---|---|
| 140 | 新橋村 七寸, about 21 cm | Fujisawa history and the Kannonji account in Totsuka history agree. Repeated coarse and fine fall over several days. Use one modern Shinbashi district fix in Izumi, Yokohama. The temple record does not specify the exact plot. |
| 143 | 日野村 六,七寸, 18–21 cm | The document 宝永砂降一件文書 identifies Hino. Use the present Konan district locality, separate from neighbouring Seki. No collection date or named parcel. |
| 149 | 桜山村 二,三寸余, about 6–9 cm or more | Ishiwata family record in Zushi history. Daytime stones then night sand over fields through lunar 12/8. The table prints **3–9 cm**, but two sun give 6 cm and the separate three-sun entry gives 9 cm. Keep the original wording and test 3 cm as the weaker minimum. The modern municipality column pairs Sakurayama with Hayama and Horiuchi with Zushi. Use Sakurayama in Zushi from the name and cited city history. Exclude later sand removal. |
| 151 | 北金目村 七,八寸, 21–24 cm | The return from Kitakaname is dated the intercalary first month of Hōei 5. This dates the report alone. No local depth is inferred from the obstructed irrigation ditch at neighbouring Minamihara. |
| 153 | 羽鳥村, 18–30 cm | Village draft 18–27, two accounts 24–30 and one 21–30 cm. Take the envelope once. The full shaku in the latter accounts is the upper endpoint. Keep blocked drains in Ōba separate. HO-070 at Fujisawa-Ōba, 1.836 km away, records A alone. No addition or reassignment. |
| 155 | 護国寺 二分～三分, about 0.6–0.9 cm | Shimodzuru's entry names Gokokuji temple, Bunkyo. The conversion cells are empty. Interpret 分 as length. The temple and Pharmacy excavation HO-072 are 3.744 km apart. |

[Chapter 2, pp. 41–42](https://www.bousai.go.jp/kyoiku/kyokun/kyoukunnokeishou/rep/1707_houei_fujisan_funka/pdf/1707-houei-fujisanFUNKA_06_chap2.pdf#page=13) and [Koyama et al. (2001), p. 83](https://www.histeq.jp/kaishi/HE17/HE17_080_088_Koyama.pdf#page=4) describe two or three bu in Edo on the first day and night. This supports the unit reading. Nothing there identifies Gokokuji as Itō's observing site. The same number may have circulated. Do not assign the temple reading to day one, add another Edo site or sum successive city reports. [Inō family records, Koyama et al. (2004), PDF leaves 8–9](https://www.histeq.jp/kaishi/HE19/08-Koyama.pdf#page=8) repeat inspectors' estimates at Subashiri in continuing fall. House eaves and buried shrine roofs provide no independent ground point at Tsuya 10.

### Locality checks and limits

The original-position column for these six additions gives the exact Japanese [GSI address search](https://msearch.gsi.go.jp/address-search/AddressSearch?q=%E8%AD%B7%E5%9B%BD%E5%AF%BA) query. Credit the Geospatial Information Authority of Japan. Read GeoJSON longitude then latitude from the sole match, except for 護国寺 where the exact title and address code 13105 select the temple. Round to seven decimals for replay. [Response and report hashes](speedway/tsuya-provenance.json) cover the saved bytes. All coordinates are modern proxies, possibly offset by kilometres from historical properties. The closest earlier section is HO-070 to Hatori. Kitakaname lies 2.274 km from HO-074. The other village proxies are each over 10 km from earlier sections. Distances use WGS84.

Of nos. 140–157, retain named original-document entries with a specific usable locality and explicit accumulation, plus the named temple. Nos. 141, 144, 145 and 157 lack amounts. Nos. 142, 146, 148, 150, 152 and 154 lack an identifiable recording site or original account to separate local accumulation from regional or drainage reports. No. 147 combines uncertain village names and city accounts. No. 156 gives Nagoya without enough location or attribution evidence. Earlier entries remain leads, particularly named returns in western Kanagawa. Different copies, local removal, drifting and later redistribution can bias even a village minimum. Applying it assumes no net addition and comparable bulk thickness. Test all six by omission and test 149 separately. No historical estimate labels a specific phase.

CiNii searches included 宝永噴火 史料, 宝永火山灰, 宝永スコリア and アラク遺跡. The Nara reports for Araku, Masagocho, Kamikasuya and Yachimata could not be fetched. The abstracts describe disturbed or buried archaeology without a verified separate thickness. The [Miura soils article](https://doi.org/10.18920/pedologist.69.1_44) remains a lead pending a measured primary contact. No village report was assigned to a mapped isopach.

### How the six partial records affect the map

[Single](../../../eruptions/fuji-1707/README.md) rises from 0.287 to 0.332 km³, its tail from 0.056 to 0.090 km³. The 8 cm footprint extends east to about 50 km from 39 km. Joint rises from 1.608 to 1.890 km³. Its tail accounts for 1.573 km³ (83%), so the spread between fits mainly reflects extrapolation. Neither the dates nor the historical units support dividing these six local amounts among the eruption's individual beds.

Removing Sakurayama (149) gives 0.341 and 1.868 km³ for Single and Joint. Removing Gokokuji (155) gives 0.335 and 1.891 km³. The new minima are harder to satisfy in blocks (Single log violation 0.320 to 0.440, Joint 0.083 to 0.104). Measured block error barely changes for Single (0.635 to 0.634) and increases for Joint (0.742 to 0.756). Measured outer error rises from 0.551 to 0.581 and 0.685 to 0.775 with 11 measured tests instead of 15. Single is unchanged to three decimals when both versions use the same 11. Treat the distal tail as weakly constrained.

## Earlier excavation revision

[Field decisions](excavations.csv) · [Field survey and review of 28 package assignments](speedway/tsuya.md#timing-of-the-two-packages) · [Hongō site registration](../fuji-hoei-revision/hongo-2002/README.md)

In the excavation revision the ledger added one partial section and revised the location of two intervals in one earlier section. Replace by evidence ID. No extra measurement enters at Hongō.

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
