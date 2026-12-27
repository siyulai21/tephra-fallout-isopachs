# Kurile Lake KO airfall across Kamchatka and northeast Siberia

[Reconstruction](../../../eruptions/kurile-lake-ko/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko) · [Reported](../../inputs/kurile-lake-ko-lavrentyev-reported.csv) · [Fitting](../../inputs/kurile-lake-ko-lavrentyev-fitting.csv) · [Phases](../../inputs/kurile-lake-ko-phases.csv) · [Provenance and checksums](lavrentyev-provenance.json)

## Lavrentyev station 43, Sea of Okhotsk

**LV28-43-5 supplies an interpreted minimum of 3 cm.** The [previous edition](baikovo-provenance.json) recorded a K0 occurrence because the study did not print both contact depths. On 27 December 2026 UTC the archived drawing recovered from PANGAEA tape resolved the boundaries independently of the sample width. We infer a partial section. The gravity core recovered 76% and the sediment beneath the ash contains reworked lenses. The minimum assumes that the continuous white layer represents retained primary ash. Local focusing or a schematic exaggeration of the layer could invalidate even this minimum. Its thickness cannot distinguish ash from phases I, II and III. Fit one undifferentiated distal record at the minimum. Compare omission and the nominal plotted separation of about 7 cm.

**Station and correlation.** [Biebow and Hütten (2002), event 98854](https://doi.pangaea.de/10.1594/PANGAEA.68102?format=metainfo_xml), 22 August 1998, 21:32, R/V M.A. Lavrentyev 28, 839 m water depth. The header 51°53.757′ N, 152°18.052′ E agrees with the register at 51.895950000° N, 152.300866667° E. [Sakhno et al. (2010), pp. 1157–1161](https://doi.org/10.1134/S1028334X10090047) give four KL samples. Their first, Lv-28-43 at 343–345 cm, fits the white sandy silt explicitly tagged K0. Their historical 7.7 ka assignment locates the marker in that paper. The other three KL sample decisions remain [below](#sea-of-okhotsk-transect). Station 43 also has a separate K2 identification at 534–536 cm in the table on p. 1158. Do not use either analytical slice as a thickness.

**Deployment check.** [LV28-43-4](https://doi.org/10.1594/PANGAEA.68101), 51°53.909′ N, 152°17.264′ E in its header, is about 947 m WNW. Its [position register](https://doi.pangaea.de/10.1594/PANGAEA.68101?format=metainfo_xml) agrees. It logs lenses at 306–315 cm, a separate deeper sandy ash and K2 lenses at 524–526. None establishes a second intact K0 bed. The nearest previously fitted station is LV29-108-5, about 89 km away. This check changes no proximal components or older lake decisions.

[Original GIF](../../sources/kurile-lake-ko/LV28-43-5_descr.gif) · [Original PICT](../../sources/kurile-lake-ko/LV28-43-5_descr.pict) · [Archived core legend](../../sources/kurile-lake-ko/LV28-43_Legend.gif) · [Source, rights and event](https://doi.org/10.1594/PANGAEA.68102) · [File hashes](lavrentyev-provenance.json)

![Station 43 gravity core with two numbered ash layers and native-pixel enlargements](lavrentyev.png)

Nicole Biebow and E. Hütten (2002), *Documentation of sediment core LV28-43-5*, PANGAEA, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The original log files and legend are unchanged. The reading sheet adds numbered pointers, nearest-neighbour enlargements and our interpretation. Source pixels use a zero-based upper-left origin, increasing downward. Crop half-open boxes (0,246,104,296) at 6× and (208,374,508,406) at 2×.

**Calibration and reread.** In the 532 × 767 GIF, the depth ticks at 0, 1, 2, 3, 4, 5 and 6 m lie at rows 74, 132, 189, 247, 304, 362 and 420. At 340 and 350 cm the ticks are at 270 and 276. Trace the horizontal lines across both the lithology and description columns. K0 lies between 272 and 276, approximately 343 to 350 cm. K2 lies between 382 and 388. A second reading by the same reviewer from native PICT v1 line coordinates gives K0 at 299 and 303 and K2 at 409 and 415. Subtract 27 for the GIF origin. These are two encodings of the same log. The end of the 635 cm core at row 441 independently gives 0.578 px/cm. Allow a full row on either side of each one-pixel contact for rounding and drawing. The smallest separation is 2 px. Using the finer 0.60 px/cm local scale gives 3.33 cm, rounded down to 3 cm. The largest graphical separation, 6 px, cannot cap the original fallout given possible loss. The [shipboard legend](https://hs.pangaea.de/Images/Cores/LV/LV28/LV28-43/LV28-43_Legend.gif) keys continuous lines to sharp boundaries and SS to smear slides. Ignore adjacent lenses, slide levels and the separate K2 bed.

Run from the repository root to verify the line records and minimum independently of image rendering. The offsets are zero-based file bytes including the 512-byte header.

```python
from pathlib import Path
from struct import unpack_from

log = Path("data/sources/kurile-lake-ko/LV28-43-5_descr.pict").read_bytes()
for offset, y in [(4175,74), (5881,272), (6380,276), (7384,382), (7683,388), (5536,441)]:
    op, top, left, bottom, right = unpack_from(">Bhhhh", log, offset)
    assert (op, top - 27, bottom - 27) == (32, y, y)
    assert left <= 242 and right >= 535
assert ((276 - 1) - (272 + 1)) * 10 // (276 - 270) == 3
```

**Search limits.** We followed `Gorbarenko`, `Kurile Lake`, `Kamchatka tephra`, `пепел Курильского озера Камчатка торф`, `Kurile Lake tephra KO Sea Okhotsk`, K0, KL and the deployment identifiers through the available paper library, Crossref, DataCite and the [station archive](https://www.pangaea.de/helpers/Cores.php?B=LV&C=LV28&S=LV28-43&ID=68102). The paper library led back to Sakhno and the Kuril surveys. The [cruise report](https://doi.org/10.3289/GEOMAR_REP_82_1999) timed out at the GEOMAR archive. The PANGAEA data files supplied the log and symbol key. OpenAlex rate limiting, DataCite timeouts and unavailable KSCNET pages left the eastern and southern searches incomplete. The paired source drawings add a controlled width for 43-5 alone. Reopen with an original numerical log, core photograph or evidence of thickness exaggeration in the cruise drawings. The K0 detection itself survives rejection of this transfer.

### Effect on the reconstruction

The 3 cm minimum lowers the [primary estimate](../../../eruptions/kurile-lake-ko/README.md) from 83.45 to 79.22 km³. Geographic measured log loss rises from 1.693 to 1.930 and 95% coverage falls from 91.7% to 86.7%. The outer-band score improves slightly, from 1.645 to 1.629. The map gives 3.93 cm at the core.

In the sensitivity runs the volume is 83.44 km³ without this log, 79.21 at the conservative minimum and 86.77 at a nominal 7 cm minimum. The direction of change depends on reading a few pixels. Recovering the original contacts would be more useful than further map interpolation.

Sensitivity runs refit Steered Phase Shapes with 1,440 angles, 385 radii and the segmented volume estimator. Their common grid differs from the publication grid.

## Earlier effect of the Shumshu and Magadan additions

The [66-site fit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d763f775184f7421e044f7c6899a9d7f4da1599c/eruptions/kurile-lake-ko) changed from **81.28 to 83.45 km³**. Outer measured log loss changes from 1.714 to 1.645. The 95% interval covers 10 of 14 outer measurements, previously 9 of 13. The map remains low at Jack London Lake (1.06 versus 3 cm) and Kamenushka (1.70 versus 5–10 cm). The Sea of Okhotsk remains sparsely sampled.

An exploratory SPS refit at 1,440 angles and 385 radial samples gives 83.44 km³, versus 81.27 for the earlier edition on this mesh. Omitting all eight G14 stations gives 81.52, omitting just their five maxima gives 81.71 and dropping the Jack London proxy gives 82.90. Omitting Baikovo gives 84.81. Replacing its 19 cm reading with a hypothetical 14 cm gives 84.15. The latter is a sensitivity case only. A local maximum bounds the preserved bed if it represents the same exposure. Erosion could invalidate its use for primary deposition.

## Deposit and sampling

The caldera-forming eruption at Kurile Lake (Курильское озеро, Kurilskoye, Il'inskaya, KO or КО) sent ash across the Sea of Okhotsk. [Ponomareva et al. (2004)](https://doi.org/10.1016/j.jvolgeores.2004.05.013), pp. 206–213 and 216, describe a continuous sequence. We count **initial phreatoplinian ash (I), Plinian pumice, ash and associated falling lithics (II), and co-ignimbrite ash fallout (III)**. We exclude density currents in I and III, ash washed down between falls, landslides, reworked tops and the later Dikii Greben' and Iliinsky products. The older pre-KS4 pumice and the low-K basaltic sand between I and II have different stratigraphic or compositional evidence.

The caldera reference is 51.45° N, 157.12° E ([GVP 300023](https://volcano.si.edu/volcano.cfm?vn=300023)). A moving vent within the depression is possible. [Paine et al. (2026)](https://doi.org/10.1594/PANGAEA.995594), Kurile_Lake, CF, give the same position and an IntCal20 median of 8.40 ± 0.02 cal ka BP for the 7,618 ± 14 radiocarbon yr BP determination. We use those calibration fields. The trailing ice-core selection fields in that export are inconsistent with the stratigraphy.

The **67 fitted locations** comprise 11 mapped sections, two further Kamchatka localities, 33 lake records, [six soil sections and one peat pit](#magadan-and-the-upper-kolyma), four marine cores, [Onekotan locality 48](#onekotan--kbp08-48), [eight Paramushir outcrops](PARAMUSHIR.md) and [Baikovo on Shumshu](#baikovo-on-shumshu). There are 50 measurements, six intervals, five maxima and six minima. Eighteen additional lake cores share published locations with selected cores. The 91 phase rows describe 85 physical sections, 77 complete and eight partial. The fitted subset has 61 complete and six partial. The phase table SHA-256 is `1322286c6e515ffb1684cd469bdf67e846c6165881949db9e9d22a5ed2f223eb`.

The observations span very different spatial scales. Treat positions as localities with the support given below. Decimal places retain the transform or coordinate conversion. Co-located cores never add thickness to one another. Distal layers remain undifferentiated even when their likely contributors are known.

## Baikovo on Shumshu

**One 19 cm fall bed.** [Ishizuka’s IKIP 2000 field report, §§3–4](https://depts.washington.edu/ikip/Geology/volcanismindex.htm) describes eleven tephras in a 130 cm column on a western sea cliff. The yellow ash extends from **83 to 102 cm** below the surface. [Figure 2a](https://depts.washington.edu/ikip/Geology/Fig.2.jpg) prints 19 cm beside this bed and shows soil on both sides. The log gives a complete local bed with no reported break or truncation. Exclude the underlying 5 cm light grayish brown ash and the younger overlying falls. The [AIST account, §4](https://staff.aist.go.jp/y.ishizuka/kuril/ikip/ikip.html) and [Fig. 3a–b](https://staff.aist.go.jp/y.ishizuka/kuril/ikip/image/Fig3Shumshu.jpg) give the same contacts and a photograph. They repeat the same survey. [Station record](shumshu.csv) · [Checksums](baikovo-provenance.json).

Ishizuka proposed KO from the colour, mineral assemblage and regional distribution. He describes glass with bubble-wall forms and grains under 1 mm, including plagioclase and hornblende. The printed age belongs to the proposed marker. There is no local radiocarbon date. [Ponomareva et al. (2004), Fig. 3F and Table 2 no. 6](https://doi.org/10.1016/j.jvolgeores.2004.05.013) support a graded KO bed on Shumshu with possible contributions from II and III. Their glass sample 99-27/1 has no secure tie to this particular cliff. Retain the IKIP correlation provisionally and the whole bed as `undifferentiated_distal`. Neither the two sample lines inside the yellow layer nor the change in grain size establish separate measured pulses.

**Position.** Both section captions give 50°43.209′ N, 156°11.709′ E. Dividing decimal minutes by 60 gives 50.7201500° N, 156.1951500° E. The datum is unstated. On WGS84 this is 103.88 km from the catalogue vent at 219°, about 14 km farther than the rough distance to the separate photograph. Full [GSHHG 2.3.7](../../../src/empirical_isopach/assets/shorelines/README.md) places the fix about 187 m inland using a local azimuthal equidistant projection. [Copernicus GLO-30](https://doi.org/10.5270/ESA-c5d3d65), N50 E156, zero-based row 1007, column 468 gives 12.8 m. Elevation falls to about 1 m two posts west, consistent with the reported 12 m cliff. Keep the printed position.

**Repeat check.** [Nakagawa et al. (2008), Figs. 2d, 3, 5 and Table 3 no. 13](https://doi.org/10.6067/XCV8668F2H) include IKIP 2000 sites. Their only Shumshu log, 59, shows the same western setting and sequence of thick soil, KO, intervening soil and a thinner lower ash labelled Zv-Su. Treat this as a likely repeat. In the 929 × 1105 image, the KO band opposite the label at x = 811–815 runs from about y = 908 to 921 pixels (top left origin), roughly 14 cm using the 94 px/m bar. The summary drawing is approximate. Prefer the original two measured contacts and explicit dimension. Never add this apparent width to the 19 cm. The same summary places 55 between Fuss and Chikurachki, overlapping the later [Paramushir survey](PARAMUSHIR.md). Without the appendix station key there is no basis for another distinct position there. Keep [48](#onekotan--kbp08-48) once on Onekotan.

**Search on 27 December 2026 UTC.** Followed the KBP survey back to the UW and AIST field accounts through searches for `"Shumshu" "tephra" Nakagawa IKIP 2000 section`, `占守島 テフラ 北千島 クリル湖`, `Шумшу тефра пепел Курильского озера КО`, `08PR-17` and `KBP 2008` in web indexes and the available paper library. The [IKIP archaeology register](https://depts.washington.edu/ikip/Sites/Listing.htm) lists Baikova 1 and Kozrevskoe 1. Neither excavation supplies a second measured KO section. Reopen if a station key separates log 59 from the IKIP cliff or establishes a distinct locality 55.

## Magadan and the upper Kolyma

[Glushkova, Lozhkin, Smirnov and Vazhenina (2014), *Вулканический пепел в голоценовых осадках Северного Приохотья и бассейна Верхней Колымы*, Vestnik SVNTs DVO RAN 3, pp. 3–13](https://vestnik.north-east.ru/2014/n3/ft_Glushkova.pdf) combine field sections and earlier logs. The [crosswalk of all 17 locations](magadan.csv) preserves the decimal commas and relates the section numbers in Fig. 1 and Table 1 to the **different** sample numbers in Table 2. Eight sites add quantitative evidence, four overlap existing lake records, two remain unresolved and three belong to a younger group. Each new site supplies one undifferentiated distal bed. The earlier Magadan-area estimate of 5–7 cm does not supply another observation.

**Reading the field record.** Table 1 on p. 5 gives *maximum ash thickness / burial depth*, both in metres. Multiply the first number by 100 for a local ceiling in cm where the log supplies no more specific dimension. The second number locates the layer. The authors distinguish primary blanket, peat and lake deposits from alluvial redeposition on pp. 5–6. They correlate the soil group with the caldera-forming event by age and composition on p. 7, and the older lake group on p. 11. Table 2 gives bulk analyses. Individual correlations vary in strength.

| Section | Adopted local ash | Evidence for one local bed |
|---|---:|---|
| G14-01, Jack London | 3 cm | Fig. 2 and p. 11 describe light grey ash at 72–75 cm, with 8350 ± 85 radiocarbon yr BP directly below. [Lozhkin et al. (2016)](https://www.osti.gov/biblio/1326882), lines 238–248 and Figs. 1–2, identify the Elikchan marker here and distinguish nearby Sosednee. Lake focusing remains possible. |
| G14-04, Pravaya Kheta | ≤3 cm | The soil horizon at 0.5 m in a terrace excavation has the expected age and composition according to p. 7. Table 2 no. 6. |
| G14-06, Khaya | ≤10 cm | Soil ash at 0.2 m in an archaeological excavation, p. 7 and Table 2 no. 5. |
| G14-08, Dondychan | ≤5 cm | Glushkova's 2002 soil section at 0.2 m. Table 2 no. 3. |
| G14-09, Karamken | ≤3 cm | Glushkova's 1999 soil section. Table 2 no. 2. The malformed depth after the slash leaves the burial level uncertain. |
| G14-10, Uptar | ≤7 cm | Lens at 0.20 m above a cultural horizon dated to 8260 ± 330 radiocarbon yr BP. The age dates the substrate. Correlation rests on stratigraphy and the regional soil survey, with no separate analysis in Table 2. |
| G14-12, km 36 | 1–1.5 cm | Fig. 2, Table 2 no. 8 and pp. 8–9 document one fall in the peat pit. Unit 4 contains yellow-grey lenses at 1.80–1.83 m. The stated lens dimensions take precedence over both the 3 cm host interval and the conflicting 5 cm maximum in Table 1. Dates on immediately underlying peat range from 7470 ± 70 to 7540 ± 70 radiocarbon yr BP. |
| G14-13, Kamenushka | 5–10 cm | Table 1 supplies only the location and an age. Use the measured main bed on p. 7 and Fig. 3 unit 3 above loam dated to 7600 ± 40 and 8150 ± 60 radiocarbon yr BP. Table 2 no. 1. Exclude the 1–2 cm fragments of reworked ash in unit 1. |

The lake and peat logs bracket the ash and the Kamenushka profile separates the main bed from redeposition. In the other five soil sections we infer whole local beds from the investigators' inventory of buried horizons and their treatment as one blanket on pp. 6–7 and 12. No additional KO layer or specific truncation is reported there. The maxima constrain the thickness of **preserved** local ash and remain ceilings in the fit. The authors report erosion at some soil exposures. If loss affected a particular section, its ceiling would not bound the original fall there. Local preservation and correlation are least certain at the sites without detailed logs.

**Positions.** Use the printed N and E degrees plus whole minutes divided by 60 at the seven land localities. Fig. 1 is schematic. The datum is unspecified and locations may be off by kilometres. Full GSHHG places all seven on land. Nearest [GLO-30](https://doi.org/10.5270/ESA-c5d3d65) post heights in table order are approximately 824, 899, 1166, 375, 183, 272 and 260 m. These checks establish plausible land positions only. The Uptar excavation and km 36 pit are 9.19 km apart on WGS84, in different hosts. Kheta is 3.63 km from Che-5 in a different setting.

At **Jack London Lake**, Table 1 gives 62°10′ N, 149°30′ E. GLO-30 tile N62 E149 row 3000, column 900 gives 927 m, on high ground. Use the [named basin](https://en.wikipedia.org/wiki/Jack_London_Lake) at 62°04′49″ N, 149°31′43″ E as a proxy. It is 9.74 km from the table position. The lake is visible in [Esri World Imagery](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/11/570/1874) at pixel (167, 73) from the upper left, also at (78, 147) on tile 12/1140/3749. Elevation is about 802 m at post (3311, 951). GSHHG omits this lake. The coring point is unknown. The basin locator is 2.48 km from Sd-1, a separate water body.

**Overlaps and exclusions.** Fig. 2 is a schematic log. No thickness comes from the width of the red symbols. Keep the existing GOLUBOY and EK4 contacts. Table 1 gives 3 cm for Priyatnoye, conflicting with the later explicit 14 cm on lines 215–228 of Lozhkin et al. Retain the later section description pending identification of the drives. Keep ALUT at 2 cm on the evidence of p. 11, [Smirnov, Glushkova and Savva (2010), p. 82](https://vestnik.north-east.ru/2010/n1/ft_Smirnov.pdf) and Lozhkin et al. lines 209–214. Table 1's 30 cm is inconsistent with the upper contacts. Smirnov et al. distinguish a Pleistocene bed far below it and separate the Uptar excavation (Fig. 1 no. 3) from the glacial deposit (no. 2). Portovaya Hill (no. 4) has compositional support on p. 83 without an individual bed dimension. Their regional 0.5–3 cm on p. 81 cannot set local depths.

Magadaven-I has a printed 0.4 m maximum, difficult to reconcile with the 15 cm soil maximum on p. 7. Retain the literal entry pending the original excavation report. The Tanon / Yuzhny section at 5880 ± 45 radiocarbon yr BP combines lake and alluvial material. Compositional similarity on p. 83 of Smirnov et al. cannot establish intact primary ash there. Podkova, Lesnoye and Khoroshee fall in the 2580–2900 radiocarbon yr BP group on pp. 11–12. Both redeposition and younger fallout remain possible.

**Search on 27 December 2026 UTC.** Followed Minyuk and Pozhidaeva (2023) through the regional journal archive to Glushkova et al. and back to the 2010 survey. Compared these with the archived lake logs, the OSTI manuscript and the 2024 Sosednee and 2025 well surveys. Searches included `Курильского озера пепел Минюк Магадан Гранд озере осадки скважина`, `Sosednee sediments well history lake Minyuk`, `Jack London Russia sediment`, `Джека Лондона`, `Uptar` and `Gulf of Okhotsk tephra K0 cores Kurile ash`. DataCite did not yield a separately keyed Jack London drive. Searches for `Вулканический пепел в торфяниках Примагаданья`, `Магадавен пепла палеолит` and the Slobodin excavation reports encountered search challenges. The available paper library returned the known KO and offshore papers for `Glushkova` and no matching `Uptar`, `Magadaven` or `Okhotsk-Kolyma` report. For the lake-name conflict, Crossref located [Anderson et al. (2014)](https://doi.org/10.1134/S1819714014060025) and the [2025 Talaya study](https://doi.org/10.7868/S3034495625060032). Neither publisher route supplied a full log in this check. Reopen with those primary logs, a new drive key, or contact-specific dimensions for the additional soil localities mentioned only collectively on p. 7.

## Southwestern Paramushir · northern Kuril Islands

[Hasegawa et al. (2011), Table 1 and Fig. 6](PARAMUSHIR.md) add eight marked YA deposits, 6–10 cm, between Fuss and Chikurachki. B06 supplies a single 10 cm KO measurement. Omit the separate 6 cm of GA. The [station ledger](paramushir.csv) links both figures, including two unnamed marks east of B10. Positions rely on the published graticule.

## Eleven sections around the caldera

![Field locations and disjoint components of the 11 proximal totals](sections.png)

[Marks, registration and heights](marks.csv) · [Source plate](https://doi.org/10.1016/j.jvolgeores.2004.05.013), Figs. 2, 4–6. Figure 5 has a single numbered log for each circle in Fig. 6. No overlay of separate phase maps was necessary. Within a section the offset between phase positions is identically zero by construction. All 11 circles have one log each. We did not use flow arrows, vents, dots for mafic inclusions, caldera limits or contour crossings as stations.

### Reading the logs

Figure 5, p. 207, explicitly assigns its scale to the schematic sections except where dimensions are printed. In the publisher PDF, measure points down from the upper left, with ticks at 344.83, 328.35 and 311.92 for 0, 10 and 20 cm. Divide vertical spans by 1.6455 pt/cm and round to whole cm. A 1 mm line displacement on a paper copy would change a reading by 1.7 cm. Use the vector boundaries. A printed metre label overrides the compressed drawing of its package. Thin unlabelled interbeds keep the figure scale. Each cell below runs from the base toward the top. The component order in `Beds_cm` is the stratigraphic order of resolved units. Multiple pulses of II have local contacts and no demonstrated one-to-one correlation across exposures (§3.2), so we combine the clean pulses **within II at that section**.

| Section | Included spans in PDF points or printed dimensions | Local interpretation in cm |
|---|---|---|
| K01 | I 344.19–342.57, II 342.57–317.88 | 1 + 15. Three pumice grades beneath the terminal flow. |
| K02 | II 326.09–289.86 | 22. Basal ignimbrite and the unrelated dark sand beneath II are outside this span. |
| K03 | I 344.19–335.93, II 332.31–266.45, III 266.45–233.58 | 5 + 40 + 20. Exclude the dark bed and stratified reworked top. The 20/65 airborne share agrees with the authors' approximately 30% on p. 211. |
| K04 | II 338.48–333.55, 331.08–307.96 and 296.42–276.71 | 3 + 14 + 12. No I above the soil. Omit dark sand and gray wash, including the gray bed ending at 266.83. |
| K05 | II 2 m, 0.7 m, 202.80–186.41 and 1 m | At least 380. Count the iron-stained bombs. Omit basal flow and two gray wash beds. See mixed cap below. |
| K06 | II 341.72–338.44, 335.97–331.20 and 328.73–312.39, then 0.8 m and 4 m with an uncertain upper transition | 490–498. Exclude basal surge, gray beds and cross-bedded III. |
| K07 | II 295.27–185.17 | At least 67. The >50 m and 3 m labels describe enclosing currents. The basal contact of the eruption is hidden. |
| K08 | II 344.36–245.67 | 60. Single pumice bed on soil beneath current facies. |
| K09 | I 344.36–341.08, II 341.08–290.08 | 2 + 31. Stop below cross bedding. |
| K10 | I 344.40–337.80, II 337.80–321.37, 319.71–314.77 and 313.11–280.20 | 4 + (10 + 3 + 20). Exclude two gray interbeds. |
| K11 | I 344.40–337.80, II 337.80–239.24 | 4 + 60. Include discontinuous sandy fallout and stop below cross bedding. |

**K05.** Section 3.3 identifies airborne ash here. The 0.4 m cap also shows lithics and weak cross bedding toward the base, continuous with the symbol group for surge material in K06. There is no contact that separately measures the airborne part. The printed dimension bounds its preserved share by 40 cm. Assigning all 40 would give 420 cm. There is no secure ceiling on original fallout at this exposed top. The fit uses only the supported 380 cm as a minimum. The 10 cm white layer sits above the thin gray separator that ends the 0.7 m package. Counting it within that label instead gives 370 cm. Both readings are tested separately.

**K06.** The three lower beds total 15 cm. Adding the labelled packages gives 495. The 4 m label does not delimit the 5 cm gray break (204.38–196.16) and final roughly 3 cm white pumice (196.16–190.71). If the label includes everything, subtract 5. If it stops at the break, add 3. We carry this reading range across the whole local fallout. The laminated and cross-bedded material above the unit boundary and the 1.4 m label belong to III currents.

In K01–04, K06 and K08–11 the paleosol and the first overlying flow, surge or reworked cover bracket the logged sequence. We infer whole local preservation from these contacts and the continuous succession in Fig. 4. This assumes that intervening wash or advancing currents did not strip additional measurable fall. Unit I is a lateral replacement by current facies in 2, 5–7 and lacks a separate layer in 4 and 8. Only 3 and 5 show distinct evidence of the III ash fall in these logs. K05 and K07 are partial even though their II measurements are complete. The two minima enter the fit as points at the stated minimum and retain one-sided interpretation in prediction tests.

### Registration and independent checks

The goal is to locate a plotted exposure, usually within a few kilometres. The common frame has a north arrow, a 157° meridian tick at x = 238.44 and a 51°30′ parallel at y = 302.88. The end ticks of the 10 km bar lie at x = 292.70 and 336.30. Use 4.36 pt/km and local east and north scales of 69.44 and 111.26 km per degree. The datum is unspecified. We treat the degrees as WGS84. Thus K03 at (294.06, 272.06) gives 157 + (294.06 − 238.44)/(4.36 × 69.44) = 157.18371° E and 51.5 + (302.88 − 272.06)/(4.36 × 111.26) = 51.56353° N. Plotting these positions back centres the numbered circles. The map radius alone is about 1.2 km. The alternate registration uses the 44 pt bar line instead of the inner tick spacing.

We checked the positions against full [GSHHG 2.3.7](../../../src/empirical_isopach/assets/shorelines/README.md) and [Copernicus DEM GLO-30](https://doi.org/10.5270/ESA-c5d3d65). The zero-based cells in the ledger use the northwest sample, 2,400 columns and 3,600 rows per degree on N51. All 11 are on land. K09 is by the Pacific at about 26 m and K11 at the western river mouth at about 5 m. K10 is on the flank west of the Kambalny summit. K05 and K07 are within the mapped valley and terrace neighbourhoods. Elevations can change rapidly within one symbol. No site was snapped to a topographic feature.

We checked [TephraKam](https://doi.org/10.5194/essd-12-469-2020), [2020 workbook](https://doi.org/10.13140/RG.2.2.23627.13606), sheet c, rows 428–441. Three Golygina analyses 98-KAM7.7, .6 and .5 match Table 2 nos. 1–3. The sample coordinate 51.8697° N, 157.0234° E lies about 3.1 km west of K01. It is a plausible tie to those three falls beneath a metre of ignimbrite but the sample register does not give the Fig. 5 number. We test that location as a replacement. The Ozernaya sample locality near 51.50433° N, 156.52777° E lies about 0.43 km from K11. Other analyses, including ignimbrite, do not give additional column thicknesses. Table 1 nos. 4–5 at Pauzhetka, no. 11 near Ust'-Bol'sheretsk and no. 12 MAG-1 are compositional samples. Table 3 gives ages and substrates, including ties to K01 and K02. The flanking peat and paleosol dates at Petropavlovsk, Avachinsky, Karymsky, Zheltovsky, Apacha and Magadan supply no separate thickness.

### Distal exposures

* **98KAM2.1** is a 6 cm bed in the Tolmacheva valley 130 km NNE (Table 2 no. 4). Use a valley locator near the eastern inlet to Lake Tolmacheva, about 135 km at 18°, consistent with the named drainage and rounded bearing. The river enters the lake from the east and leaves on the west ([Russian river description](https://ru.wikipedia.org/wiki/Толмачёва_(река)), State Water Register 19080000212120000026563, [lake](https://www.geonames.org/2120536)). The exact outcrop could lie kilometres away. We test the other end at 157.585831° E, 52.613472° N and omission.
* **115M-96/2** is the 10 cm bed at the Mitoga River mouth (Table 2 no. 5). [GeoNames 2117196](https://www.geonames.org/2117196) at 52.92641° N, 156.13049° E gives 177.7 km at 338°, agreeing with 180 km NNW. The point is about 6 m seaward of the full resolution coastline, within the river mouth. Copernicus N52 E156 shows the low coastal strip here. Retain the source locator. The 50% ash fraction in §4 refers to the region. Both samples probably combine II and III in a graded bed. They are whole local thicknesses by the field descriptions, without verified individual phase contacts.
* **99-27/1** on Shumshu samples the middle of the bed. The knife in Fig. 3F has no documented length. The [Baikovo depth](#baikovo-on-shumshu) comes from the IKIP section. **MAG-1** has confirmed KO glass, but 5–7 cm describes multiple outcrops around Magadan. The circle in Fig. 8 labels the city. Neither the regional 10–30 cm in the northern Kurils and western Kamchatka nor 0.1 cm from unnamed upper Indigirka lake sediment identifies a unique section. Do not assign a town, island or river centre to these observations.
* **CKB-2** is a 3 cm Elikchan core bed (Table 2 no. 8, 60°45′ N, 151°53′ E). The authors analysed its glass and used this thickness in §6. The printed point lies on land about 2.3 km from the [EK4](https://doi.org/10.1594/PANGAEA.838575) fix. It gives 1,085 km, short of their rough 1,200 km. The same minute coordinates occur in the 2005 field report for the lake. There is no secure match to an individual section. Fit the logged EK4 record and test CKB-2 there as an alternative observation at its published position. The 2005 2 cm bed and the Minyuk logs come from later sampling.
* **EL1** is the central Elikchan-1 log of [Lozhkin and Anderson (2020)](https://doi.org/10.34078/1814-0998-2020-4-13-23), pp. 14–18. White-gray ash at 140–142 cm lies between horizontally layered silt beds above basal peat. The authors describe a sorted regional marker of matching chemistry and age in all four lakes. We use this 2 cm once for the central section. Their 1–2 to 5.5–6 cm variability in lake 4 illustrates how shore input can inflate thickness. There are no unique additional core positions in that range.

The rotated Fig. 1 in Lozhkin and Anderson labels lakes 1 through 4 west to east. The first lake is the nearly oval, roughly 900 × 700 m basin at the head of the Maltan, west of the divide. In [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9) its centre falls at global Web Mercator tile coordinates (1887 + 114/256, 586 + 18/256) at zoom 11. This gives the EL1 locality to about a lake radius. The small intervening lakes and elongate fourth lake are consistent with the published map. N60 E151 places the flat 799 m surface of lake 4 near 60.7294° N, 151.8856° E. This is an independent check on the position of the group. The same imagery at zoom 11 places the two Tolmacheva alternatives at tile (1920, 670), local pixels (327, 224) and (125, 199) respectively. For x beyond 255 continue across the tile edge. Geographic conversion uses longitude 360x/2ᶻ − 180 and latitude atan(sinh(π(1 − 2y/2ᶻ))) in degrees for fractional tile x,y. These are approximate landmark readings. No imagery is redistributed.

## The lower tephra in the lake cores

[Well-by-well decisions](wells.csv) cover all **68 wells in 23 lakes** in Minyuk et al. (2025), [Russian article and companion translation](https://journals.rcsi.science/0203-0306/article/view/308535), [DOI](https://doi.org/10.7868/S3034513825040041). We used Tables 1–2 of the Russian paper and cross-checked the authors' English version at the same record. The table reads down the left half and separately down the right. Glukhoe, the 24th lake of Table 1, has isolated glass in sand and silt, without a Table 2 well or a recoverable bed. In the ledger, `_` transcribes the printed dash in the lower column. A lone number means a depth and `?` preserves a tentative assignment. None means zero. The upper tephra is a separate, younger horizon, including the ashes in LB-1, Podkova, Chukcha and Bezymyanka. Do not count it or the comparison slide from MR06-04 PC-6R.

The authors logged and photographed Livingstone cores, confirmed glass by transmitted light and compared major elements, magnetic properties and mineralogy. They attribute the lower rhyolitic, weakly magnetic marker to KO. They describe generally clear boundaries, locally blurred by bioturbation, and variable preservation linked to basin processes. Chemistry alone cannot diagnose local primary deposition. We use the full stated lower interbed thickness (deeper minus shallower contact in cm) where bed form is supported, both contacts are internal and there is no individual evidence of transport or damage. These are **inferred complete deposits at the core**, without decompaction or an assumed phase partition. Focusing, loss and compaction remain important. No lower layer was declared at nine wells. Ten entries in Sapog, Forel and Ui are microscopically identified glass accumulations or erosional remnants, including the 38–39 and 131–133 cm windows. Four other single-depth entries lack measurable contacts. Four affected by freezing and one affected by flowing water are held out of the thickness inventory. They have no demonstrated transfer from mixed or missing host to original bulk fallout.

### How one observation is chosen

The two 2023 drilling reports give distinct hole positions. Elsewhere Table 1 often gives only **one coordinate for a lake**, even where the wells differ. Treat decimal minutes as minutes. For example, `6108.339` and `15219.966` mean 61 + 8.339/60 north and 152 + 19.966/60 east. The datum is unstated. The code `CH` identifies the Chistoe survey and `TA` the Talskaya survey. `T1` denotes a lake locator from the 2025 paper, with uncertainty up to the lake dimensions. Printed resolution is much finer than this uncertainty.

We use one physical log per mapped position for fitting, favouring a documented, internally bracketed bed and direct sedimentological or analytical checks, then the first usable Table 2 well. The phase register keeps 40 eligible wells with their own SectionIDs, including the 16 alternate logs at shared positions. They do not add extra fitted observations. [Provenance](provenance.json) lists these and two additional historic cores in `phase_only_sections`. We test the highest of the alternative full well readings in the 2025 table and one reading per lake.

| Group | Cross-check and decision |
|---|---|
| Chistoe and LB | [Minyuk et al. 2022](https://doi.org/10.31857/S2686739722070131), [2023](https://doi.org/10.34078/1814-0998-2023-2-21-41), Fig. 1, sampling text and Table 3, and [2024](https://doi.org/10.31857/S0016752524010078) give repeated and adjacent holes. The 2025 Chistoe position specifically matches Chs-7. Use Chs-2 with its detailed analyses, Chs-4b (4б), Chs-6, Chs-7 and Lb-2. Chs-1 gives the same 4 cm as Chs-2. Chs-4 and 4a terminate at the base of their 3 and 4 cm recoveries and remain partial minima. Chs-4b and 4c (4в) penetrate below a 4 cm bed. Chs-5 has no KO entry. The 2023 total lengths of Chs-1 and Chs-6 differ from 2025, but the KO contacts agree. Gas escape could disturb beds. The stretched magnetic anomaly discussed on p. 71 is in the upper ash. |
| Talskaya lakes | [Minyuk et al. 2023](https://doi.org/10.34078/1814-0998-2023-3-18-35), Tables 3, 5–7 and Figs. 2, 4–6 resolve individual holes. Gz-1 starts at 196.5 or 196 cm and ends at 198, hence 1.5–2. The later table resolves Gz-4 at 84–84.5 cm. Gz-6 at 100–103 cm is confirmed in the discussion. The 2025 paper finds similar grain sizes across this lake despite local thickness differences. Use Shcht-2 and all three measured Nalimnoye holes. Shcht-1 stops short. The authors report ash in all Nalimnoye holes on p. 29, but Table 7 marks Nal-1 with a question mark. It shares the Nal-2 position. Keep its occurrence separate without imputing a depth. No tephra was detected in GB-2 and GB-3 (p. 27), and GB-4 has no thickness. Do not treat washout as a measured absence. |
| Disturbed logs | Use the original Russian Fig. 7 captions. Panel а shows Хар-5 and б shows Щт-3 with crack fill. Panel в shows fractured Гз-5. Panels г and д distinguish intact Че-5 from disrupted Че-7. Panel е shows a current-influenced inclined lamina at Goluboe, also documented for ГБ-1 in 2023. Keep 1.5 cm from the tables and 1.7 cm from the text as local readings only. No independent endpoints bound pre-erosion or pre-focusing fallout here. |
| Grand and Chernoye | Gr-13 has a 1 cm layer and associated analyses. Gr-15 and Gr-16 span 1.5 and 4 cm at the lake locator. The log with intact structure at Che-5 has 2 cm, supported by Che-1 and Che-6. Gr-2 and Che-2 have only single depths. For the earlier 12 cm Goluboye bed, see the independent log below. |
| Zelenoye, Khariuzovoye, Bolshoe | Retain the queried lower bed at Zl-2 (2 cm) with Zl-4 (2.5 cm) as a separate alternative. Its question mark concerns correlation. Both contacts are given. Use Khar-1 and Bol-1 with their other admissible cores kept separately. Single-depth Har-3 gives no width. |
| Sosednee and Vodorazdelnoye | [Pozhidaeva et al.](https://doi.org/10.31951/2658-3518-2024-a-4-550) place Sosednee at 62°03′29.62″ N, 149°31′21.18″ E, within metres of Table 1, and describe the volcanic layer in upper organogenic silt. Use Sd-1, with Sd-3 and Sd-4 as alternatives. Both Vd holes have 0.5 cm. [The independent lake locations](https://doi.org/10.31951/2658-3518-2024-a-4-475) also give 63°44′08″ N, 148°13′04″ E for Vodorazdelnoye. |
| Gulyaevskoe Bolshoe | Gulb-1 has one depth, 56 cm, but the authors identify an intact thin ash lamina explicitly free of bioturbation in Fig. 7ж (7g). The ruler in the same plane allows an approximate **0.05–0.20 cm**. In the crop below the 53 and 59 cm ticks are near y = 89 and 474, about 64 px/cm. The bright line beneath the callout runs near y = 289 at x = 130 and y = 282 at x = 195. A few pixels of bright centre through the diffuse edges span about 3–12 px across the face. Divide by 64 and round out to the half-millimetre reading scale. This interval describes a photographed layer. The separate pale mottling near 58 cm is outside it. Test a ceiling and omission. |

| Shchuchye, Yakutia | The 347 cm Shchya-1 has a single depth of 244. [Lozhkin et al. (2018)](https://doi.org/10.1111/bor.12316), [manuscript](https://www.osti.gov/biblio/1497945) lines 106, 187–209, Fig. 2 and Table 1, identify the same 347 cm TSL core. The tephra separates gyttja at 244–244.2 cm. Use 0.2 cm and the 2015 field study’s fix of 63°21.039′ N, 140°59.500′ E. The two DM columns retain Table 1 of 2025, about 122 m away. The date at nominal 245 cm in the earlier Table 2 gives no extra width. |

### Other cores and repeat visits

[Lozhkin et al. (2016)](https://doi.org/10.1134/S1819714016040047) describe the early cores. Line references use the [public manuscript](https://www.osti.gov/biblio/1326882), whose Figs. 1–3 show the sites and logs. Its numbered tables were absent from the copy inspected. Lines 143–160 discuss grain sorting, glass, composition and the KO correlation. Lines 347–354 warn of local redistribution. Ponomareva et al. §6 had already warned about reworking in some lakes. We use a discrete bed within an intact logged succession as evidence of a preserved local fall. We retain the measured thickness even when unexpectedly large or small, test possible focusing separately, and exclude explicit mixtures and disturbed laminae.

| Record | Primary evidence and decision |
|---|---|
| Elikchan series | Lines 103–128 and Fig. 2 agree with EL1 and the **1.5 cm** bed in [Anderson’s EK4 core](https://doi.org/10.1594/PANGAEA.838575) between silts at 2.130–2.145 m in the north-central basin. Its position is in the lake, about 235 m from the Grand locator. In Elikchan-3 the central 135–150 cm interval mixes ash and plants. The 1–15 cm range spans multiple sites and includes dispersed ash. An interval of core depths across these wells gives no individual mass or enclosed fallout thickness. |
| Grand and Chernoye | [Kokorowski et al.](https://www.osti.gov/biblio/965078), Methods, logged a chemically identified layer at 185–187 cm in the 285 cm E4-5 central basin core. Che84 has a 205–208 cm bed in 285 cm at Chernoye (lines 129–135). These are different wells from all of the 2025 entries. Both have lake-level locations only. Keep them in the phase register with the relevant lake position, leaving Gr-13 and Che-5 as the fitted choices. |
| ALUT | Lines 209–214 and Fig. 2 give a 2 cm bed in horizontal silt in the Bilibin Range. Use the mapped basin [GeoNames 13625921](https://www.geonames.org/13625921). The much deeper 650.5–650.8 cm ash belongs to a different event. |
| PRY | Priyatnoye had a stable Holocene succession after reflooding, with a 14 cm bed (lines 215–228, Fig. 3). Use the neighbouring small basin NW of Chernoye as a **provisional** locator. It is the nearest distinct sizeable basin in the moraine complex. The gap between water margins appears several hundred metres, larger than the study’s approximate 200 m. An original survey is needed for a definitive identification. |
| GOLUBOY | Lines 229–237 and Fig. 3 identify the thick bed in the centre of Goluboye, consistent with [Lozhkin’s archived log](https://doi.org/10.1594/PANGAEA.838619). The 1.610–1.730 m bed separates compact grey and blue-grey silt. Use 12 cm here with a focusing warning. The disturbed GB-1 bed is in a different core and stratigraphic interval. The minute fix in the archive falls on land. Use the 2025 Table 1 lake position instead. The older 3 cm Tschuchye report has no secure drive tie. Minyuk and Pozhidaeva (2023), p. 27, identify the earlier Taloe (2000) and Shchuchye (2014) lake as present-day Nalimnoye. The 2016 name alone cannot justify assigning 3 cm to either Shcht-2 or a Nal well. |
| JUL | [Anderson et al. (2010)](https://doi.org/10.1016/j.yqres.2009.09.008), [manuscript](https://www.osti.gov/biblio/991529) Tables 1 and 2, give KO between laminated and massive silt at 128.6–128.8 cm in the 443 cm core. The easternmost occurrence in Fig. 1 of the 2016 account is consistent with a Kilgan Massif locality. The longitude 153°93.33′ E is malformed. Treat **both** printed numbers as possible decimal degrees, 61.2025° N, 153.9333° E. A lake of approximately the stated size (450 × 250 m) lies immediately east. Use its centre provisionally. Copernicus N61 E153 gives about 905 m compared with 880 m reported. Interpreting 20.25 as true minutes moves the site about 15 km north into rugged terrain. The later lake register below supports the decimal reading. The coring point remains uncertain. |
| ELGENNYA | [Anderson’s log](https://doi.org/10.1594/PANGAEA.838577) shows white-grey tephra bounded by silts at 3.086–3.099 m (1.3 cm). Use its bay position, corroborated by site 4 and the Elgennya column in Figs. 1–2. Site 5, Jack London, has a schematic band here. [Glushkova et al. (2014), p. 11](#magadan-and-the-upper-kolyma) supply the actual 3 cm thickness. Older unresolved Sosednee cores do not negate the later logs. |
| SMOR | [Lozhkin’s 1995 core](https://doi.org/10.1594/PANGAEA.838768), 1.700–1.701 m in silt. Lines 249–260 and Fig. 3 support 0.1 cm here. The authors prefer chemical agreement and an alternative chronology to a 6,840 ± 150 BP date below the bed. This is a tentative northern limit. Use the lake centre indicated by the core description close to the shared minute fix in the archive and the 2025 discussion. Test removal. |

### Independent checks on the lake locations

[Lozhkin et al. (2018), Table 3](https://doi.org/10.1111/bor.12316), [manuscript leaf 44](https://www.osti.gov/servlets/purl/1497945#page=44), list the lakes at whole-minute precision. These coordinates constrain the basin names. The distances below run from each mapped centre to the published minute pair. Retain the lake centres and the positional uncertainty of the individual cores.

| Entry | Lake register | Comparison |
|---|---|---|
| PRY | 18 · 61°02′ N, 151°43′ E · 893 m | The selected basin lies 0.80 km from the rounded fix. The mapped centre rounds to both listed minutes. This supports the basin NW of Chernoye despite the uncertain shoreline separation. |
| JUL | 20 · 61°12′ N, 153°56′ E · 880 m | The register cites Anderson et al. (2010). Both the decimal reading of the malformed 2010 position and the mapped centre round to the listed minutes. The offset is 0.46 km. The northern alternative at 61°20.25′ is inconsistent with the register. |
| SMOR | 2 · 64°46′ N, 141°06′ E · 798 m | The register lists “Smordinovye”. This longitude puts the lake within 0.14 km of the inferred centre, closer than the 141°07′ value used to start the imagery search. The conflicting age remains relevant to the tephra correlation. |
| GOLUBOY | 17 · 61°07′ N, 152°06′ E · 810 m | This longitude puts the location 8.58 km from the 2025 site. Keep the more detailed 2025 lake position. The separate section and age checks above still apply. |

We checked all 32 fitted lake locators against imagery. Names, plate positions, setting, and register coordinates carry more information than a shoreline mask that omits small basins. For the three inferred centres the following offsets reproduce the readings in the same global tile system as EL1 at zoom 12. Add **(−60, −33)** pixels east and south from Che-5 for PRY, **(+20, 0)** from the decimal reading for JUL, and **(−40, −1)** from (141.116667° E, 64.766667° N) for SMOR. The offsets identify geographic proxies. Allow at least lake-scale uncertainty, several kilometres for disputed sites and allow for the elevation discrepancy at JUL. No changes to the background shoreline were made.


## Marine evidence and search coverage

### Sea of Okhotsk transect

[Sakhno et al. (2010), pp. 1157–1161](https://doi.org/10.1134/S1028334X10090047) identify four KL samples using their 7.7 ka age label. For the catalogue age use the calibrated value above. Their p. 1158 chemistry table gives sample intervals. To find bed contacts and match deployments, compare each interval with the original core descriptions in the PANGAEA registers. Use the coordinates for each deployment in its PANGAEA event register. The four accepted beds are undifferentiated distal ash. Retain only the surviving coherent thickness, conditional on primary settling without focusing or redistribution into the bed.

| Logged core | Contact evidence, cm below seafloor | Decision |
|---|---|---|
| [LV29-108-4](https://doi.org/10.1594/PANGAEA.126507), 52°01.311′ N, 153°35.059′ E, 625 m water depth | Derkachev and Nikolayeva, II-96. The light sandy to silty ash at 313–315 matches the KL analysis. The log distinguishes a grey lower horizon at 315–316. Ash also occurs in overlying diatomaceous sediment at 305–313 and in lenses and burrows below. | **≥2 cm**. Omit the grey horizon of unverified identity and all dispersed material. |
| [LV29-108-5](https://doi.org/10.1594/PANGAEA.126508), 52°01.330′ N, 153°35.006′ E, 627 m | Lembke, II-97, identifies K0 after Gorbarenko. The 393–403.5 interval includes a nodule, a continuous 2 mm layer at 395.5 and a large lens. | **≥0.2 cm** from the continuous layer alone, assuming a surviving primary lamina. Exclude the mixed transition at 382.5–395.5, nodule and lens. Correlation here comes from the core log itself. |
| [LV29-112-2](https://doi.org/10.1594/PANGAEA.126510), 50°13.497′ N, 154°17.369′ E, 1,309 m | Derkachev and Nikolayeva, II-100. A single 494–510 massive ash layer grades from a sharp sandy base into silt with pumice. The authors log bioturbation at 494–499 and gas cracks near the base. Sakhno et al. identify the thick bed by its 507–510 sample and rare earth composition. | **≥11 cm** from 499 to 510. Neither the 3 cm chemistry window nor the full 16 cm including the disturbed top enters as an exact thickness. |
| [LV29-106-2](https://doi.org/10.1594/PANGAEA.126505) and [106-5](https://doi.org/10.1594/PANGAEA.126506) | The 54–56 KL sample matches 106-2. Its ash survives as lenses shaped by burrowing with admixture above and ash-filled burrows below. The adjacent 106-5 log lacks the same horizon at this depth. | Occurrence only. No continuous bed measures 2 cm here. |
| [LV28-43-5](https://doi.org/10.1594/PANGAEA.68102) and [43-4](https://doi.org/10.1594/PANGAEA.68101) | 43-5 labels white sandy silt K0 near the 343–345 sample, above strongly bioturbated silt. The deeper 534–536 sample is K2. 43-4 shows ash lenses at 306–315. | [≥3 cm in 43-5 from scaled log lines](#lavrentyev-station-43-sea-of-okhotsk). Keep 43-4 outside the fit. |

The [108-4 register](https://doi.pangaea.de/10.1594/PANGAEA.126507?format=metainfo_xml) gives 153.58431667° E. The header on II-96 instead repeats the longitude printed on II-97, 153°35.006′ E, about 61 m west. Preserve the register coordinates for both deployments, about 70 m apart. Their different logs and separate depths preclude summation. The large difference in preserved thickness at short range warrants testing these cores separately. Neither has a demonstrated complete section.

The [KOMEX receipt](komex-provenance.json) pins the seven earlier files. The [Lavrentyev receipt](lavrentyev-provenance.json) adds the native vector drawing and shipboard legend. These stations are separate from the four mixed intervals below. Neither a regional thickness maximum nor a map contour supplies a point.

### Marine sensitivity before LV28-43-5

Adding the three Sea of Okhotsk cores changes the integrated median from 71.23 to **65.31 km³**. The 108-4 and 108-5 deployments sample the same neighbourhood with very different degrees of preservation. The map gives 1.75 cm at both 108 sites. It gives only 5.61 cm against the 11 cm minimum at 112-2. The 1 cm contour encloses 40 of 48 sites. The southern reach remains weakly constrained. The fit uses the stated minimum thickness at each site. For holdouts, they test one-sided exceedance separately from measured loss.

Exploratory refits keep the current method and the same 45 land and lake stations. The following tests change the offshore evidence only.

| Marine constraints retained | Median volume (km³) |
|---|---:|
| Only LV29-108-4 | 54.88 |
| Only LV29-112-2 | 85.10 |
| Both, without the thin 108-5 remnant | 70.90 |
| All three, treating all 16 cm including the mixed cap at 112-2 as a minimum | 70.20 |
| All three, with the mixed cap excluded | 65.31 |

The two three-core fits differ only in whether the mixed cap counts toward the minimum. The published fit uses the 11 cm minimum. Its outer holdout retains all 12 previous stations. Measured log loss falls from 1.311 to 1.296 there and rises from 1.550 to 1.583 across geographic blocks.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.583 (40) | 95.5% | 1.355 (5) | — | 3.595 (3) |
| Quadrants | 1.973 (40) | 81.8% | 1.909 (5) | — | 6.106 (3) |
| Outer distance band | 1.296 (11) | 100.0% | — | — | 1.821 (1) |

### Earlier mixed intervals

[Gorbarenko et al. (2000), Table 1](https://doi.org/10.1594/PANGAEA.780657) provides the station register. [All 24 interlayers at 16 stations](okhotsk.csv) keep the printed label, metres below sediment surface and interval width. The authors use a digit in K0. Of these, **four** match the black-square group in Ponomareva Fig. 8. The other 20 have different designations. The relevant windows are LV27-8-4 at 1.53–1.55 m, Vulk-34-98 at 1.73–1.75 m, M-946 at 0.30–0.35 m and M-969 at 1.50–1.58 m. The latter two have a question mark. The deeper K2 in M-969 is separate. At Vulk-34-98 the corrected ages in [Table 3](https://doi.org/10.1594/PANGAEA.780664) of 4.85 and 9.44 radiocarbon ka at 0.99 and 2.04 m bracket the event. Compare the [companion station table](https://doi.org/10.1594/PANGAEA.780662).

Ponomareva et al., p. 216, expressly describe bioturbation. A 2, 2, 5 or 8 cm window in sediment gives neither a primary bed thickness nor a secure one-sided bound. Mixing adds host sediment and may carry material out of the interval. The retained ash mass, losses, and conversion from compacted marine material to bulk fallout are unmeasured. We keep these records for two stress tests. Neither contributes to the reported or phase sums.

### Search on 26 December 2026 UTC

* **Kamchatka and the northern Kurils.** Crossref searches included `Kurile Lake caldera eruption`, `Kurile lake KO tephra sediments northern Kurile Shumshu ash`, `пепла Курильского озера`, `Маркирующие прослои пеплов на Камчатке` and `シュムシュ島 千島 テフラ カムチャツカ クリル湖`. We checked full papers, their section and sample references, the [TephraKam workbook](https://doi.org/10.13140/RG.2.2.23627.13606), and the available paper library. The glass analyses help identify samples. Replicate analyses are not replicate sections. [Bazanova et al.](https://doi.org/10.1134/S0742046316030027) give 8–10 cm on Onekotan without a unique station tie. The [Onekotan section below](#onekotan--kbp08-48) distinguishes KO from Zv-Su at a located site. The [older Pauzhetka eruption](https://doi.org/10.1016/j.jvolgeores.2018.10.006) is outside this target. No verified extra column was recovered from the Rinkleff thesis search.
* **Lakes and peat.** We searched for `Lozhkin Anderson KO Elikchan tephra lake ash Siberia Magadan`, `Эликчанских озер Магадан тефры`, `озера пепел курильского озера Магадан голоцен торфяники Камчатки`, `Lake Chistoye Minyuk Magadan sediments tephra cores`, `Джульетта озеро Магаданская область пепел` and `Indigirka Lake tephra Siberia Holocene`. Russian journal archives and the OSTI author manuscripts resolve more than their abstracts. We queried PANGAEA by lake, including Elikchan, Smorodinovoye, Elgennya, Goluboye, Julietta, Priyatnoye, Alut, Jack London and Shchuchye variants. [Glukhoye](https://doi.org/10.1594/PANGAEA.838617), [Podkova](https://doi.org/10.1594/PANGAEA.838737) and [Tanon](https://doi.org/10.1594/PANGAEA.838782) include other horizons. Glukhoye and Podkova have younger ash, and the Tanon correlation remains uncertain (2016 discussion). Fig. 3 in the manuscript includes more than one age group.
* **Offshore.** We searched `Sea Okhotsk KO tephra Gorbarenko Derkachev tephrochronology marker layers`, `вулканический пепел КО курильского озера Охотского моря` and `Kurile Lake tephra KO marine cores boreholes ODP Kamchatka ash layers`, checked the Okhotsk archive and followed the Detroit Seamount work on [ODP Leg 145 Sites 882, 884 and MD01-2416](https://doi.org/10.1029/2023GC011126). We found no additional secure KO thickness there. No ODP/IODP hole supplies a fitted coordinate. OpenAlex rate limits and intermittent DataCite failures limited discovery. Those failures supply no negative evidence.

The largest opportunities are field notebooks for the missing intermediate and southern sectors, local contacts on the northern islands, an original Julietta and Priyatnoye survey, and direct measures of ash in the marine sections. Additional glass-only inventories would mainly confirm presence. No published isopach was sampled for a station or used for calibration.

### Source replay and rights

The repository carries transcribed measurements, interpretations, attributed station data, a new diagram and generated products. Original papers, imagery, core photographs and third-party files remain outside the repository and release. PANGAEA lithologies (Anderson and Lozhkin) and station records (Gorbarenko et al.) are [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The age export (Paine et al.) and [GeoNames](https://www.geonames.org/) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted units, selected horizons and amended locators as described. [Copernicus DEM](https://registry.opendata.aws/copernicus-dem/), GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided independent elevation checks. The source hashes in the provenance record identify the files inspected.

With lawful copies in the exact editions listed, run the following from the repository root using PyMuPDF. The output is local to `results/ko-reader/`. Compare each marked circle to Fig. 6 and its numbered logs in Fig. 5. The final two images show the offshore context and Gulb-1 scale.

```sh
python - Ponomareva.pdf Minyuk-RU.pdf <<'PY'
import csv, sys, fitz
from pathlib import Path

out = Path("results/ko-reader")
out.mkdir(exist_ok=True, parents=True)
ko, wells = [fitz.open(f) for f in sys.argv[1:]]
p, logs = ko[10], ko[8]
marks = list(csv.DictReader(open("data/audits/kurile-lake-ko/marks.csv")))
for m in marks:
    key = m["SectionID"]
    i = int(key[1:]) - 1
    x = 238.44 + (float(m["Lon"]) - 157) * 69.44 * 4.36
    y = 302.88 - (float(m["Lat"]) - 51.5) * 111.26 * 4.36
    assert abs(x-float(m["Fig6_x_pt"])) < .001
    assert abs(y-float(m["Fig6_y_pt"])) < .001
    p.draw_circle((x, y), 6.4, color=(1, .1, .05), width=.5)
    p.get_pixmap(matrix=fitz.Matrix(6, 6), clip=fitz.Rect(x-19, y-18, x+19, y+18)).save(out/(key+"-site.png"))
    u = [70.54,107.49,144.49,181.49,223.29,265.10,307,348.68,388.87,426.55,462.82][i]
    logs.get_pixmap(matrix=fitz.Matrix(6, 6), clip=fitz.Rect(u-10, 88, u+33, 353)).save(out/(key+"-log.png"))
p.get_pixmap(matrix=fitz.Matrix(2, 2)).save(out/"locator.png")
logs.get_pixmap(matrix=fitz.Matrix(3, 3)).save(out/"sections.png")
ko[13].get_pixmap(matrix=fitz.Matrix(3, 3)).save(out/"offshore.png")
wells[14].get_pixmap(matrix=fitz.Matrix(3, 3), clip=fitz.Rect(408,240,538,414)).save(out/"Gulb-1.png")
PY
```

### Onekotan · KBP08-48

[Nakagawa et al. (2008), KBP cruise report](https://doi.org/10.6067/XCV8668F2H), Figs. 2, 3 and 5 and Table 3, identify two separate ash-fall markers. Table 3 no. 13 is Kurile Lake **KO** (glass SiO₂ 75.7–77.9 wt%, K₂O 1.9–2.3 wt%). No. 4 is the older Zavaritskii **Zv-Su** marker. The report expressly extends KO to Onekotan. Table 1 ties the Fig. 3 column numbered 48 to 49°24′06.0″ N, 154°49′06.6″ E (ITRF) through charcoal 08-ON-1-9 and soil 08-ON-1-11. They locate one log. Neither dated sample alone supplies the thickness.

Read the north Kuril panel of Fig. 3 at its native 929 × 1105 resolution. The JPEG SHA-256 is `15c8b96c2c7abc549650ef045f837e39cdec4d29f4124d51a06a4e360c92cba5`. Coordinates start at zero in the upper left. Follow the two **sloping** lines from the KO-labelled ash in log 59 via 55 to 48. They bound the light ash just beneath checkered scoria. At x = 581–586 the upper line lies at y ≈ 912 and black soil begins at y ≈ 921. The horizontal ties around y = 923–927 delineate the separate lower Zv-Su ash. Exclude the intervening soil and that lower ash.

The 1 m bar at x = 279 spans y ≈ 952–1046. Allow 92–96 pixels for the ruler, 911.5–913 for the ash top and 920–921.5 for its base. Rounding 100 × 7/96 to 100 × 10/92 cm outward gives **7–11 cm** for KO. Both contacts appear within a continuous section. Keep the complete local interval as undifferentiated distal ash with no internal pulse allocation. The independent island-scale 8–10 cm report overlaps this interval and supplies no additional station. The plotted group of Onekotan sites in Fig. 2 cannot distinguish #47 from #48 at map precision. The available coordinate table supplies neither the Paramushir #55 nor Shumshu #59 fix. Do not transfer #56 or #58 coordinates to those columns. The [IKIP report](#baikovo-on-shumshu) supplies a measured Shumshu section independently.

## Validation design for the earlier 45-site survey

The following sensitivity runs and map assessment describe the [pre-KOMEX survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/kurile-lake-ko-pre-komex-reported.csv). See the [updated 67-site fit and holdouts](../../../eruptions/kurile-lake-ko/README.md) for the published model.

We first assembled 38 locations. During a coordinate check on Elikchan, the earlier archived logs came to light. We stopped the preliminary runs after inspecting some coarse results and holdouts. We replaced CKB-2 with the better located EK4 and added seven observations based on primary reports. That decision concerned field evidence. We applied the same model, comparison thresholds and validation rules to the revised data. The new results are a replay with prior exposure to overlapping observations.

The official fit uses the registered `angular-reach+regional-flanks` method. We fixed the input files, comparisons and nine train/test partitions before running this edition. No coordinate pair occurs on opposite sides of a split. Separate wells and neighbouring lakes have correlated preservation histories, so spatial transfer is harder to judge than the number of rows suggests. We retained the repository’s rule of fitting each minimum as a point and scoring the withheld minimum by exceedance. For intervals, retain both endpoints and score the probability between them.

### Sensitivity tests

[Sensitivity results](sensitivity.csv) compare the median fields on a coarser grid than the published map. For each variant, rebuild the fitting input from its reporting convention, fit the registered primary model with the standard accelerated arithmetic, and use the following five views of the fitted model.

* `regional` is the published method. `crosswind` applies the crosswind correction to the pre-flank fit. `gap` uses that pre-flank fit alone.
* `trend` uses the fit before any gap correction. `smooth` uses its smooth narrow parent or the protected smooth fit if the transport step was not taken. A gate may leave two or more results identical.

Sample each model’s median at 32 evenly spaced bearings and 65 standard radial nodes, including the vent and opposite point. Integrate the interpolated log field with `within_cells`. Report superlevel areas at 4 and 16 cm, the outer 4 cm crossing on every fourth bearing in chart kilometres and predicted cm at five fixed localities. Compare each model to its own base. Flag changes of at least 10% in integrated volume, a new or lost 4 cm crossing, or a shift of at least 25 km on a listed bearing. These flags are diagnostics. Only the standard full-resolution run supplies the catalogue estimate. The radial spacing can change when a set omits the nearest point.

| Variant | One change to the input |
|---|---|
| `cap420`, `low05` | Give K05 all the cap as an exact 420 cm, or a 370 cm minimum with the 10 cm layer absorbed into the label. |
| `low06`, `high06` | Treat either endpoint at K06 as measured. |
| `no-coash03`, `weak04-10` | Reduce K03 to a 45 cm minimum, or treat K04 and K10 as minima for possible loss. |
| `golygina`, `register`, `vent`, `outlet` | Use the TephraKam K01 tie, 4.4 pt/km on Fig. 6, a caldera point at 157.15° E and 51.46° N, or the Tolmacheva outlet. |
| `CKB-alt`, `wells-high` | Substitute the published 3 cm Elikchan fix for EK4, or use the highest eligible full readings among the wells at shared 2025 positions. |
| `gulb-ceil`, `large-ceil`, `lakes-ceil` | Test upper limits at Gulb-1, at PRY and GOLUBOY together, or across all Siberian sites. Use the upper endpoint for a range. These tests assume thickening only, a condition that cannot be verified. |
| `mixed-ceil`, `mixed-exact` | Add the four marine windows, including tentative identifications, as ceilings or as naive equality observations. Both are counterfactual. |
| `per-lake`, `siberia` | Keep one record per lake, or remove all 32 lake readings. The first retains Chs-2, Gr-13, Gz-1 and Nal-2 in their respective groups. |
| `uncertain`, `large-lakes` | Remove the disputed and indirect localities PRY, JUL, SMOR, GOLUBOY, EK4, 98KAM2.1, Zl-2 and Gulb-1 together, or remove just the two thick Siberian layers. |
| `partial`, `tall`, `omit-…` | Remove K05 and K07 together, both thick near-source logs K05 and K06 together, or the single named location. The omission column records all deletions. |


### Prediction away from the fitted sites

We refitted all nine train/test splits separately and checked their memberships, observation classes, losses and coverage against the publication files. The catalogue averages folds with equal weights. Counts below also show the effect of pooling individual sites. Smaller negative log scores are better within the same type of observation.

* **Geographic blocks.** Measured loss 1.550, 64.1% coverage at 50% and 95.2% at 95%. The latter corresponds to 38/40 individual measurements. Both misses are unusually thick cores. Withheld medians at PRY and GOLUBOY are about 1.31 and 1.61 cm against 14 and 12 cm. Neither section went into the choice of method or tuning. Focusing is plausible, but prediction errors do not establish reworking. When the entire group of eleven nearby sections is withheld, the predicted median at K06 is roughly thirty times too small. Measured coverage omits that interval. The two minimum and three interval losses are 1.530 and 3.745.
* **Quadrants.** Measured loss 2.088 with 78.8% mean 95% coverage. The four groups have 4, 1, 2 and 33 measured values, covering 4, 1, 2 and 5 of them. The resulting **12/40** pooled coverage is only **30%**. Removing the northwest quadrant leaves eight training sites and loses all Siberian controls. The 28 measured misses all exceed the upper predictive limit. Mean measured loss in that fold is 4.499. Losses across eligible folds for minima and intervals are 3.039 and 6.306.
* **Distal block.** With 27 training rows, all 11 measured values lie inside 95% limits. Measured loss is 1.311, with 72.7% coverage at 50%. Interval loss is 2.309 for one withheld interval. This test retains evidence along the long axis. It supplies little reassurance about the direction of dispersal in an unobserved sector.

The directional failure limits transfer to unsampled regions. Lake-to-lake variability, sparse coverage over the sea and the smoothing of very thick proximal readings all matter. The geographic score alone obscures those limitations.

## Geological assessment of the earlier 45-site map

[Three-scale reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/README.md) · [Shape checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/support.json) · [Volume calculations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

Treat the geometry and bulk volume as provisional. We integrated the signed grid again using all 193 radial nodes and 240 bearings. Its seven displayed levels each form one nested loop. No sampled ray re-enters above threshold between 1 and 64 cm at the displayed levels or at 3, 5, 10 and 30 cm. No resolved 2% chord turns reach 20° inward or 90° outward. The low-level checks at 0.1, 0.25 and 0.5 cm also show no separate islands. Smoothness does not establish the width of the footprint.

* **Proximal.** The vent is the maximum at 132 cm. The 64 cm loop reaches 15.8 km to the west, contains K03 (65 cm) and K04 (29 cm) but misses K11 (64 cm). The 128 cm loop is only about 2 km in radius and encloses no station. K05 and K06 are roughly 8 km from the reference vent and reach at least 380 and 490 cm respectively. Local medians of about 90 cm are too low. The map smooths away the high near-source thickness contrast.
* **Intermediate.** The longest radius changes from about 75 km NW at 32 cm to 317 km NNW at 16 cm. The 30 cm contour encloses about 9,913 km² with a longest radius of 94 km. Fig. 8 of Ponomareva et al. maps only II at 30 cm where ignimbrite covers the pumice. Our line represents all primary fall. The 10 cm line extends about 445 km and overshoots the measured 10 cm on the Mitoga coast, where the map gives 23.8 cm. The map also gives 14.1 cm against 6 cm in the Tolmacheva valley.
* **Full extent.** The longest 1 cm radius is 1,223 km at 342°. This NNW direction agrees broadly with the published axis and the presence of fine ash far across the Sea of Okhotsk. The 1 cm loop encloses 37/45 stations. It misses Khar-1, Sd-1, Bol-1 and ELGENNYA at or above 1 cm. The 5 cm radius reaches only 647 km, short of the Magadan occurrences in Fig. 8. The 4 cm loop misses three Chistoe beds and both thick eastern lake beds. The 3 cm area is about 520,000 km². The authors inferred 2,009,600 km² by extending that level to Elikchan. These very different estimates reflect different assumptions about lake thickness and dispersal over water.

At all three scales the relief, labels and symbols are legible. Closely spaced wells overlap on the full map. The numbered observation plates and site tables resolve the records. The largest gap between sampled azimuths extends 68.4° clockwise from 20.5° and carries 5.07 km³, or 7.1% of the integrated median. Overall **69.4%** lies outside the station convex hull and **6.6%** beyond the farthest lake (about 1,741 km in the equal-area chart). An edge of the survey can look like a thinning flank.

### What the volume measures

The whole-Earth median integral is **71.23 km³ of bulk airfall**. The pointwise lower and upper quartile maps integrate to 33.76 and 158.18 km³. The method gives no joint volume interval. Agreement with the order of magnitude of the authors’ roughly 60–94 km³ argument for fall in §6 is weak support, given the area discrepancy above. Their 140–170 km³ total includes ignimbrite and other products.

The thickness–√area comparison extends the same integrated inner 61.25 km³ using 28 site-bracketed ranks from 64 to about 0.595 cm. The eight-segment exponential yields **67.40 km³** and Weibull **65.37 km³**. The power law yields **282.24 km³**, of which about 221 km³ comes from its tail beyond the selected contours. Its log-thickness error on those ranks is about 0.50, compared with 0.002 for the segmented fit and 0.069 for Weibull. The power-law integral diverges on an unbounded plane. Even with Earth’s finite area its shallow decay is poorly supported. We do not use it as an independent upper bound.


### Dependence on the field evidence

The coarse median integral of 70.64 km³ is 0.8% below the publication run. Using the same observations gives 74.64 for crosswind, 77.63 with gap thinning alone, 77.63 before gap thinning and 74.55 km³ for the smooth parent. The primary field therefore has less material in unsurveyed directions than these alternatives. Its 4 cm westward reach is about 325 km against 344 km before the flank correction.

**The distal evidence as a group controls the scale.** Removing all 32 lake readings leaves just 13 observations. The coarse result falls to 24.69 km³ and 4 cm reach due north drops from 583 km to 191 km. Giving every lake only an upper bound yields 23.10 km³, with 186 km to the north. Neither experiment captures the confirmed thin ash in the far field. Keeping one record per lake instead gives 74.24 km³. Taking the larger bracketed alternatives at shared well positions gives 72.76 km³. Omitting the eight disputed or indirect locations together gives 72.10 km³. The occurrence of primary fallout across the sea matters far more than small shifts of the published lake locators.

The two thick eastern records have more local influence. Removing PRY and GOLUBOY yields 68.38 km³ and treating both as ceilings gives 68.35 km³. The 4 cm crossing due north moves inward by about 117 km in each test, while the NW crossing moves outward by about 45 km. The caps in the four **marine** windows change the estimate to 45.48 km³ and pull in the 4 cm NW radius by about 208 km. Using the host widths as if they measured pure ash gives 85.29 km³. This reversal illustrates why those mixed intervals require an independent transfer to bulk fallout.

**Local thickness and integrated volume respond differently.** Omitting both very thick proximal sections reduces their predicted medians from about 90 to 47 cm but increases the coarse volume to 77.31 km³. The area exceeding 16 cm increases from about 75,800 to 91,100 km². With K05 or K06 omitted separately the volumes are 74.36 and 75.04 km³. The alternative contact readings at these two sites each change volume by less than 1%. Dropping the measured co-ignimbrite ash at K03 and retaining the rest as a minimum changes the volume by less than 1% as well. Changing the 29 and 37 cm values to minima leaves the fitted values unchanged by design. Moving the vent gives 73.10 km³, using the Golygina register tie gives 70.97 km³ and the alternative map scale gives 70.77 km³.

The SMOR omission raises the integral by 7.0% to 75.60 km³ and shifts the NW crossing outward by 46 km. Omitting Gulb-1 changes volume by less than 0.1%. Only the two marine scenarios and the two experiments weakening or removing the entire lake record cross the 10% volume threshold for the primary method. In addition to those four, both thick-lake tests, selecting one well per lake, omitting the disputed group, dropping both very thick proximal logs and removing SMOR cross the 25 km threshold. All eight sampled bearings retain a 4 cm crossing. All 140 comparisons across the five models passed the numerical checks. These checks test the calculations. They cannot resolve the field uncertainties.

## Onekotan edition before the Paramushir observations

The [Onekotan map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/deposit.png) uses 49 regional observations. There are 73 entries in the phase register. With Angular Reach and regional flanks, the whole-Earth median map integral changes from [65.3092 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2d6c31bc630db1ad4f19b26f5d083991d1cfc515/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/README.md) to **67.9593 km³**. The prior fit omits only the new observation, so the volume comparison also measures its influence.

The 1 cm display floor includes only 41 of 49 sites. The southern turn reaches Onekotan, where the 8.83 cm median lies within the 7–11 cm log estimate. Its continuation past the island and the far northern closure lack comparable constraints. Keep the coverage warning.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.595 (40) | 95.6% | 1.617 (5) | — | 3.390 (4) |
| Quadrants | 2.012 (40) | 81.1% | 1.966 (5) | — | 5.172 (4) |
| Outer distance band | 1.328 (12) | 100.0% | — | — | 1.867 (1) |

Measured negative log loss before and after the change, in table order, was 1.583 → 1.595 · 1.973 → 2.012 · 1.296 → 1.328. Smaller values indicate better prediction. Compare like observation types. The 95% column is measured coverage averaged across populated folds. Outer holdout membership compared with the previous edition — Added `Gz-3`. [Predictions by fold](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/folds.csv).
