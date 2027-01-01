# Fuji, Subashiriguchi-Umagaeshi 6

[Station register](stations.csv) · [Map decisions](maps.csv) · [Numbered maps](numbered.webp) · [Station details](cards.webp) · [Provenance](provenance.json) · [Sensitivity plan](design.json)

Yamamoto et al. [2020, Fig. 51](https://www.gsj.jp/data/bulletin/71_06_02.pdf#page=58) and [2011, Fig. 5](https://www.gsj.jp/data/bulletin/62_11_02.pdf#page=8). Maps and open files courtesy of [GSJ, AIST](https://www.gsj.jp/license/license.html), base maps from [GSI](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html). We cropped the panels, added station keys, enlarged details and interpreted the readings.

[Case and Atlas](../../../eruptions/fuji-su-6/README.md) · [Reported sections](../../inputs/fuji-su-6-reported.csv) · [Fitting file](../../inputs/fuji-su-6-fitting.csv) · [Phase observations](../../inputs/fuji-su-6-phases.csv) · [Sensitivity results](sensitivity.csv)

## Which eruption the field represents

Only Enryaku and B–Tm had explicit ninth- or tenth-century CE ages in the previous catalogue. SU-6 adds a small basaltic fall in that interval. [Yamamoto et al. (2020), Table 1, §§5.22–23, pp. 573–575 and Figs. 48, 51–52](https://doi.org/10.9795/bullgsj.71.517) separate two falls previously grouped under SU-6. Keep the entire **older** scoria fall, also called Sb-b. At the type section (127), 8 cm of sandy windblown sediment separates it from SU-5. The Kōzushima-Tenjōsan marker (838 CE) below SU-6 and the younger Subashiriguchi 2 lava of about 1000 CE above it bracket the authors' estimate of **about 900 CE**. No particular historical year follows from these contacts.

SU-6 contains well-sorted lapilli and locally bombs. At 97 the lower 35 cm contains bombs and lapilli, the upper 35 cm vesicular spinose lapilli without an ash matrix. Both count. The overlying bomb bed has a different chemistry. The authors distinguish SU-6′ by higher K₂O and Zr and link it to the Takamarubi lava and the 937 CE Jōhei eruption. The six CQ widths at 97, 101, 132, 147, 148 and 149 belong to that separate event. The associated spatter, remobilized lava, SU-5 below and SU-7 above also stay outside the sum. The 170 cm at B05 in [Yamamoto et al. (2011), Fig. 5 and §3.14](https://doi.org/10.9795/bullgsj.62.405) thus resolves into **70 cm SU-6 and 100 cm SU-6′**.

The inferred outlet lies under Subashiriguchi 2 lava between the fifth and eighth stations. There is no exposed SU-6 vent to survey. Use the local-plane centroid of the covering unit's C003 footprint, **138.7491388° E, 35.3692308° N**, as a reproducible proxy. See [GSJ 777](https://www.gsj.jp/publications/pub/openfile/openfile0777.html), [crater polygons](../../sources/fuji-holocene/Fuji_craters.zip), record 162, and the [centroid routine](../../../benchmarks/pacific_fuji_sources.py). C010 would follow the younger spatter. Sharing the proxy and terrain with [Enryaku](../fuji-enryaku/README.md) leaves the true positions of both outlets uncertain.

## How the readings were chosen

In [GSJ 702](https://www.gsj.jp/publications/pub/openfile/openfile0702.html) Table 1, row = locality + 3. CO gives **15** thicknesses in cm among 233 stations. CP holds clast size, including unmeasured sizes at positive sites. No blank CO cell supplies a zero or ceiling. The ledger retains all 233 site keys, the neighboring prime and SU-7 fields, and the earlier and later log checks. The [archived workbooks](../../sources/fuji-holocene/README.md) and [locality names](../fuji-enryaku/stations.csv) allow a direct check. E is latitude and F is **east** longitude despite the W heading. The maps confirm the hemisphere. The eight matched [GSJ 732](https://www.gsj.jp/publications/pub/openfile/openfile0732.html) Table 2 coordinates agree to within 0.5 m.

- Of 62 Table 3 logs in 732, eight have the target. Check B against D and the change in bottom depth A. At 020802-3, B7 spans 135–170 cm and B6 spans 100–135 cm. The two disjoint readings replace D6 in the phase register. The totals files contain the sum once. At 020804-1 the faint upper lamination has no separate measured width. The 15 other GSJ sections including A14 supply one whole local SU-6 bed each. Neither named component has more than one resolved site, below the [eight-position mapping threshold](../../../docs/methods/known-beds.md). There is no independent phase map.
- At 101 the newer 115–167 cm interval below 23 cm of prime replaces the 56 cm in [GSJ 601](https://www.gsj.jp/publications/pub/openfile/openfile0601.html) and B07. At 124 the log entries in 601 (大日堂 B17) and 732 (031101-1 B16) agree at **5.5 cm**, with contacts at 417.5 and 423 cm in 732. CO and the two maps show 5. At 127 both editions and maps agree on 7 cm.
- Keep **102 and 131** separate despite 8 m separation. The same observer recorded different field IDs and different SU-5 thicknesses (10 and 13 cm) at the two positions. In 020804-2 the 14 cm bed spans 20.5–34.5 cm between SU-7 and soil. The 47 cm on A10 matches 090917-1. One symbol cannot resolve both stations. Neither reading belongs to the other section.
- At 123 use the 10 cm at 65–75 cm in 031031-4, with FA10 in G7. The 14 cm at this section belongs to SU-3. Table 3 row 15 in 702 assigns FA10 to 128. Preserve the conflicting locality as a sample lead only. Neither CO nor the 090913-4 log supplies an SU-6 thickness there.
- The remaining seven CO stations have a corresponding dot on Fig. 51. For 148–151 retain the individual survey IDs and station coordinates despite changes to the older road nomenclature. At 174 keep the workbook value 4112801 as written.

**Completeness.** All 16 GSJ sections represent the observed local fall as complete. The eight logs have contacts on both sides, including superposed younger falls at 97, 101 and 102. For the other eight the classification is inferred from unqualified whole-unit station labels, the absence of a truncation report and the register's explicit use of bounds for other units. No unseen lamina has been restored. The general warning about loss of loose fallout before measurement in 2020 §2.1 concerns estimation of original emplacement. It does not identify a cut contact at any particular SU-6 section. The sensitivity tests open each section as a minimum and then all together.

## Registration and legacy names

Use the [map ledger](maps.csv) beside the [numbered originals](numbered.webp) and [3× crops](cards.webp). Blue marks cross-check station records, green gives a new location and red marks withheld or superseded observations. The arrows point to station centres. ND codes the explicit absence symbols on the older map. No detection threshold is specified. The curves, boundaries and blank areas contribute no observations.

- **A, 2020.** Read Fig. 51, PDF page 58, image 355, 992 × 666 px. With the top left as origin, multiply the row (easting, northing, 1) in JGD2011 Japan Plane Rectangular VIII (EPSG:6676, metres) by the fitted matrix in [provenance](provenance.json) to get (x,y) in pixels. Fit both axes by least squares on the 14 listed controls. WGS84 offsets range from 21 to 80 m, or 26 to 131 m when each is withheld in turn. The RMS errors are 55 and 78 m respectively. Prefer surveyed coordinates over inverse map positions.
- **A14.** The one unmatched dot lies inside the control network. Its 8 is next to a point west of the 10 at A13. The two symbols are about 309 m apart on the map. Inverting (386.4, 513) gives 138.77927° E, 35.35752° N, 258 m from the nearest catalogue position (123). Refitting without each control moves the result by at most 18 m. The digits preserve the inversion. Allow roughly 135 m for positioning given symbol size and withheld offsets.
- **B, 2011.** Render PDF page 8 at 5 px/point, clip (298, 480, 538, 611), 1200 × 655 px. Keep north up, use 273 px per 5 km and average the translation from eight controls at this scale. Fitted offsets span 59–221 m and withheld offsets 68–253 m. B06 is a possible earlier 50 cm reading at 103 but lies 498 m away. The cluster, repeated value and lack of an independent ID leave no basis for counting a new exposure. B08, B10 and B11 have unsized nondetections. B10 and B11 coincide with marks in the older SU-5 panel, not measured beds of this fall.
- At the forest road, 2011 Table 1 assigned S-24-5-3 at 148 to SU-6. The 2020 correlation moves that horizon to prime and selects S-24-5-2 for SU-6. B01 and A03 locate the same survey, but the earlier 8 cm is superseded. B02 at 151 is unlabeled in this panel. The later 20 cm belongs to SU-6. At 149 the earlier 16 cm S-24-7 is now SU-7. At 147 the earlier 12 cm corresponds to prime. No columns were added across stations.

[Kobayashi et al. (2007), Figs. 2, 4 and 6–10](https://doi.org/10.9795/bullgsj.57.409) illustrate why a subdivision code cannot be transported unchanged from outcrop to outcrop. Keep the published panels at the source. Two older profiles give materially different graphical widths.

| Exposure | Contact check and use |
|---|---|
| Dainichidō East 051127-2 | Sc4 (S-24-6) above the marker. In the 935 × 672 px Fig. 6 image the edges at y ≈123 and 145 span about 16 cm against 141 px/m. Fig. 4 agrees. Fig. 2 puts it near 138.83008° E, 35.34765° N, just 75 m from 124, within the [registration uncertainty](../fuji-su-1/README.md). The later §5.22 explicitly links this unit to 124. Prefer the two editions of the measured 031101-1 log. Test both replacing that value and treating the mapped point as a different cut. |
| Yamanaka road 1, 051128-1 | Fig. 10, 743 × 696 px, metre ticks near 73 and 215. Sc6 spans y ≈147–193 (about 32 cm). Its upper neighbor Sc5 starts near 133. Keep those separate. Fig. 4 shows a similar partition. The same field ID in 702 and the revised point A03 both give 13 cm for the target. Prefer this explicit measurement in the revised scheme. Test the graphical alternative. |
| Fifth station 040604-2 | The old S-24-7 (Sc3) spans two assignments at 101 in 2020 Table 1. Keep the newer bed breakdown. Sc4 there corresponds to SU-5. The nearby 041104-1 and 041104-2 Sc3 and Sc4 occurrences in Fig. 4 lack an independent separation of SU-6 from prime. No replicated thickness or borrowing between cuts. |
| Roads 2–4 and Kyū-Umagaeshi NE | Retain the modern station readings and adjacent-unit fields for 149–151 and 147. Road 2 has reworked material below, road 4 a composite column. Do not use either whole column as a measurement. Follow the location and field ID on the road 3 and 4 panels where the prose is inconsistent. |

## Receiving records and search limits

On 1 January 2027 the search covered GSJ maps, stratigraphy, sampling sheets and open files, Japanese and English bibliographic records, the full lake study and earlier paper checks. Queries included Fuji, Subashiriguchi-Umagaeshi, Subasiriguchi, SU-6, Sb-b, Takamarubi, 900 AD, Lake Yamanaka, peat, borehole, marine cores and IODP in Sagami and Suruga bays. Japanese terms included 富士山, 須走口馬返6, 須走口スコリア, 山中林道, 降下火砕物, 平安時代, 小山町, 山中湖 湖底堆積物, ボーリング, 忍野 湿原, 相模湾 海底 コア and 駿河湾 海底 火山灰. CiNii, Crossref and DataCite returned records. OpenAlex and some Crossref queries were rate limited. No verified peat, offshore cruise, drill hole or marine station supplied a target thickness. Tarōbō JMA-V28 in the 2011 appendix offers no quantified SU-6 tie.

- [Lake Yamanaka, Yamamoto et al. (2023), Table 1, §§4.2–4.3 and Fig. 5](https://doi.org/10.1016/j.qsa.2023.100091). In the 1998 YA-1 core, YA-T26 is normally graded black scoria, listed as **15 cm** at 240–265 cm depth. The endpoints differ by 25 cm. Keep both facts unresolved. The authors place it at 747 ± 65 CE in the revised chronology. YA-T27 is 5 cm at 225–230 cm. They explicitly find the proposed age matches of these beds with S-24-6 and S-24-7 inconsistent with stratigraphic order. YA-T28 (1 cm at 100–101 cm) and YA-T29 (2 cm at 83–85 cm) lack a specific SU-6 tie. Keep YA-T1 through YA-T25 as older context. The 2018 surface grab is a separate sample.
- The same paper's south-shore trench MF20-01 (35°24′8.09″ N, 138°52′0.93″ E) contains IY1–IY28, including subdivisions of IY21, IY25, IY26 and IY28. IY27 is 14 cm at 84–98 cm, beneath IY28a and b. The lower sequence includes the suggested YA-T20/IY25 correlation. None uniquely identifies SU-6. Keep all trench and core occurrences outside this fit. The [earlier reservoir-age study](https://doi.org/10.14863/geosocabst.2021.0_194) also provides no secure station match.
- [Prior source checks](https://github.com/siyulai21/tephra-fallout-isopachs/issues/558#issuecomment-8266131527) cover Sugimoto (2024). The Ebina Hongō KA dwelling 25, Ayase Miyakubo SI007 and six pits, former Mekujiri River locus 3 well and channel fill are Enryaku leads. The Mitsumata C paddy record may be disturbed, and Kami-Yokoyama lacks ash without a stated threshold. These provide no SU-6 width. The archaeology files returned service errors and [Koyama (1998)](https://doi.org/10.18940/kazan.43.5_349) timed out on this check. The Sb-b link follows the published 2020 crosswalk. The [earlier paper request](https://github.com/siyulai21/tephra-fallout-isopachs/issues/563#issuecomment-8264337315) already covers those sources.

## Koyama profiles added on 1 January 2027

[Koyama (1998), pp. 352–354, Figs. 2–3](https://www.jstage.jst.go.jp/article/kazan/43/5/43_KJ00001052598/_pdf#page=4) · [All ten columns and picks](koyama.csv) · [Tentative occurrences](archive-sites.json) · [Registered checks](design.json)

The present register contains **20 complete sections and 21 disjoint observations**. The four new readings represent the entire locally preserved Sb-b fall. The figures show its upper and lower contacts, with loam separating the overlying Sb-a and the underlying units. The separate **3–45 cm** in the text is the thickness of intervening loam. The fifth-station **25–35 cm** is a regional thickness description, and **1–2 cm** is maximum clast size. None gives site-specific endpoints. Two scaled values near 24 cm lie within line-reading uncertainty of the low end.

**Where the correlation holds.** Koyama describes sorted, vesicular black flakes. Follow the corresponding symbol below the poorly vesiculated, sandy Sb-a in each southern log. [Yamamoto et al. (2020), §§5.22–24](https://doi.org/10.9795/bullgsj.71.517) identify Sb-b with SU-6 even after splitting the bomb-rich upper unit from it. In GSJ 732 Table 3, 020804-1 rows 12–13 distinguish 23 cm of bombs over 52 cm of sorted spinose lapilli, with no soil between them. In 020804-2 row 8 and 020804-5 row 9 the lapilli occur without a reported prime bed. At the type section 090913-2, the soil below row 9 contains the 838 marker. The four accepted bands resemble the sorted fall, with no separate bomb unit, change in texture, or evidence of transport drawn in the band. The assignment relies on facies, position and the revised correlation. There is no direct chemical or marker test at these four cuts. Keep possible unresolved SU-6′ as a reason to test omission.

| Koyama site | SU-6 estimate | Reconciliation |
|---|---:|---|
| 17, trail entrance | 34 cm | Its roughly 185 cm Hōei cover differs from 10 cm at 104 and 60 cm at 101, the two closest GSJ positions. Its lava base and intervening beds further distinguish the log from 101. |
| 12, below the new fifth station | 24 cm | The Hōei package is again nearly 2 m. A possible revisit at [SU-7 A05](../fuji-su-7/README.md) only supplies the overlying fall. No accepted SU-6 row there. Compare 041104-1 without adding the older Sc3 width. |
| 11, Ōmuro Sengen Shrine | 24 cm | Separate map symbol and elevation from 12. The section ends in lava where 12 has additional beds and lahar. Yamamoto's 2011 Loc. 11 is the type section at 127, farther east. |
| 77, western connector road | 14 cm | A loam gap of about 32 cm separates this band from the thick Sb-a. The thin older fall and thick open-base Yu-2 below are distinct. Closest survey station 147 lies 943 m away. |

**Connector 58.** Keep the approximately 9 cm band as a separate occurrence. The elevation and cover support a distinct cut from 147, as does the [earlier Yu-2 comparison](../fuji-s22/localities.csv). But at 147 only 227 m away, the comparable local sequence has 5 cm SU-7, 12 cm SU-6′ and 10 cm SU-5 (GSJ 702 Table 1 row 150). [Kobayashi et al. (2007), Figs. 4 and 7 and p. 420](https://doi.org/10.9795/bullgsj.57.409) place the glass peak between Sc4 and Sc5 at 051127-1. Both post-marker falls remain possible on age alone. Even the prime clast size at 147 is only 1 cm. At this close spacing the absence of a bomb symbol cannot settle the identity. Test a separate 9 cm fall. Koyama's 130 cm here and 20 cm at 67 are Yu-2.

**Northern profiles.** In Fig. 3 the named Sb-b at 67 ties to 64 and then 42. No correlation line for this bed runs to the southern group. At 64 the text also reports 11 lower beds, including 5 cm of black scoria in loam above 5 cm of red-brown volcanic sand. A similar succession occurs at 42. The related poorly sorted candidate flow deposit at 36 has at least 60 cm exposed. Keep the lahar and ash under 28 separate. The map position for 64 is also within 289 m of the accepted 10 cm at 174. At 67 the other labelled beds are Yu-2, S-19, S-18, Om and S-12.

The proposed Sb-a on the Kofuji forest road lies **below** the 838 marker at 041105-2 (Kobayashi et al., pp. 427–428). A still lower band cannot automatically be transferred to a post-838 eruption. The wording switches between Sb-a and Sb-b on those pages, and p. 427 gives contradictory age descriptions for Sc2–3. Use the local stratigraphy. Withhold the entire northern chain pending an independent match. Keep the surface scoria, open-base sections at 71 and 75 and lava at 74, 37, 41, 92 and 94 as [other occurrences](../fuji-su-7/README.md#reading-sb-a-by-locality). No SU-6 width follows from those reports, the mirror find beneath Takamarubi lava, or unlabeled map points.

**Replay.** The original J-STAGE PDF was recovered after the earlier timeout. CiNii searches for 須走口スコリアb, 須走口馬返6, 富士山 連絡道西 須走口, 新五合目下 御室浅間神社 スコリア and Subashiriguchi scoria returned no additional station table. The published sections, adjoining text, 2011 correlation table, 2020 revision, GSJ 702 and 732 do not supply individual numerical widths and coordinates for these older field IDs. Replace the graphic picks if field sheets surface.

Use the [SU-7 registration and private replay](../fuji-su-7/README.md#reading-sb-a-by-locality) and [four controls](../fuji-su-7/controls.csv). Fig. 2 is PDF page 4, 3 pixels per point, crop (52, 66, 451, 352), 1197 × 858. Invert the fig2 matrix in provenance using EPSG 6676. For instance (607.5, 674) gives 138.77853° E, 35.36891° N. The bar gives 19.65 m per pixel and printed dots span about nine pixels. The largest errors are 328 m fitted and 437 m withheld. Eastern positions extend beyond the control network. The ledger's nearest distances use unrounded positions against all 233 GSJ stations.

For Fig. 3 use PDF page 5 at the same scale, crop (81, 60, 418, 490), 1011 × 1290. Both panels use top-left origin, rightward x and downward y, with first pixel centre (0.5, 0.5). Read across each band near Column_x. Ticks at y = 1233, 1155 and 1077 give 200 cm per 156 pixels. After a first visual estimate I rechecked the contacts at 5× using line centres and horizontal pixel intensities. Thus at 17, (344.9 − 318.1) × 200 / 156 gives 34.36 cm. The ledger keeps both self-readings. Vary each contact and scale tick by one pixel, divide the shortest span by 158 and the longest by 154, multiply by 200 and round outward. ReadLow_cm and ReadHigh_cm describe graphic sensitivity only. Use the rounded centre readings as in SU-7. No field measurement error is assigned.

The following addition to the private replay creates unmarked enlargements for every candidate, including 67, and overlays the picks on the complete figures. Run at repository root after the linked replay. Keep the copyrighted extracts outside Git.

```python
import csv
from pathlib import Path
from PIL import Image, ImageDraw

out = Path("/tmp/su7-review")
for source, xkey in [("K-original", "x"), ("columns", "Column_x")]:
    base = Image.open(out / (source + ".png")).convert("RGB")
    marked = base.copy()
    draw = ImageDraw.Draw(marked)
    for row in csv.DictReader(open("data/audits/fuji-su-6/koyama.csv")):
        x, loc = float(row[xkey]), row["Loc"]
        top = float(row["Column_top_y"] or 300)
        bottom = float(row["Column_base_y"] or top)
        y = float(row["y"]) if xkey == "x" else (top + bottom) / 2
        crop = base.crop((int(x)-64, int(y)-63, int(x)+64, int(y)+63))
        crop.resize((640, 630), Image.Resampling.NEAREST).save(out / f"SU6-{source}-{loc}.png")
        if xkey == "x":
            draw.ellipse((x-6,y-6,x+6,y+6), outline="red")
        elif row["Checked_cm"]:
            for edge in [top, bottom]:
                draw.line((x+48,edge,x+61,edge), fill="red")
        draw.text((x+5, y-20), loc, fill="red", stroke_width=1, stroke_fill="white")
    marked.save(out / f"SU6-{source}-check.png")
```

## Earlier 16-section geological review

The figures below and [sensitivity table](sensitivity.csv) document the earlier register, phase SHA-256 `39bae4796dd9bf8ff225d34257305603349c773e7dbab4db2ad0d47e19799d22`. The [new plan](design.json) freezes the 20-section comparison and splits. Consult the [case page](../../../eruptions/fuji-su-6/README.md) for published results.

The single field gives **0.012109 km³ bulk**. The mapped core contributes 0.005054 km³. The segmented continuation below the 11.3 cm join contributes 0.007055 km³ (58.3%). Independent quadrature gives 0.01210886 km³. The 2020 estimate of 0.008 km³ bulk (0.003 km³ dense rock) uses the restricted area of the 8 cm isopach with an explicit source-side cutoff. The older 0.006 km³ minimum used a different deposit definition. Neither determined the fit.

At 9, 25 and 55 km view widths the 2, 4, 8, 16 and 32 cm loops close around the proxy, enclosing 16, 15, 14, 8 and 4 stations respectively. The axis points ENE (about 78–79°), more easterly than the NE description in 2020. The peak of 84 cm lies at the proxy, 1.09 km upslope from the 70 cm at 97. It is extrapolated. There are no western controls. The field smooths across the fifth-station cluster, estimating about 28 cm at both the 14 and 47 cm sections. It underpredicts the 52 cm at 101 (25 cm) and overpredicts the 16 cm at 129 (34 cm). The fit also varies in the outer part of the field. A14 receives 15.9 cm against 8 and 124 receives 3.3 against 5.5. Use the map for the regional pattern, with limited confidence in the peak, western closure and distal volume.

The segmented mean absolute log errors are **0.684** over four spatial blocks (16/16 sections) and **0.572** in the outer quarter (4/4). Corresponding native profile errors are 0.668 and 0.465. Each withheld section takes all its readings with it. These are development checks.

The previous plan fixed the comparison before fitting. [Sensitivity results](sensitivity.csv) give predictions at the original 16 locations, maximum radial reach in km at three levels, and the maximum factor change at those sites. The baseline uses the published prediction grid. Each alternative refits the same section model and measures the outer crossings from its segmented field. The omission test at 97 holds out the full 70 cm sum. All 47 planned alternatives returned fields.

- Three exceed the 20% criterion. The summit control gives 0.01852 km³. Removing the three proximal stations with thick overlying prime gives 0.01506 km³. Treating every section as a minimum yields 0.02039 km³. None doubles a site prediction. The C003 endpoints give 0.01109–0.01432 km³. Dropping the close pair yields 0.01260 km³. Moving A14 by 135 m changes volume by less than 1%. Dropping any one site gives 0.01037–0.01343 km³.
- Four additional checks address legacy graphics. Substituting the 16 cm Sc4 reading at 124 gives 0.01692 km³. Keeping 124 and adding Sc4 as a separate nearby exposure gives 0.01680 km³. Substituting 32 cm Sc6 at 148 gives 0.01511 km³. All three exceed the volume criterion. Moving the 50 cm at 103 to B06 instead gives 0.01241 km³. The highest priority is to reconcile the Dainichidō and road 1 contacts in the original field notes.
- The Atlas **All data** download includes the 70 cm catalogue total at 97 alongside the two 35 cm beds. Use the 17 phase observations for a disjoint partition, or the 16 reported totals for a site inventory.
