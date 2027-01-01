# Akutan tephra across the eastern Aleutians

[Reconstruction](../../../eruptions/akutan-1600/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-1600) · [Reported](../../inputs/akutan-1600-reported.csv) · [Fitting](../../inputs/akutan-1600-fitting.csv) · [Phase readings](../../inputs/akutan-1600-phases.csv) · [Layer decisions](layers.csv) · [Checksums](provenance.json)

The **28 sections** on Akutan (17), Unalga (1) and Unalaska (10) include 13 measurements, 11 minima and four ranges. The [Waythomas section ledger](waythomas.csv) extends the network eastward across Akutan. The field-based uncertainty is greatest at eroded exposures, on the coast and in the scaled Hot Springs Valley log. See the [current reconstruction](../../../eruptions/akutan-1600/README.md) for model estimates.

## Which eruption and which beds?

Use the [AVO summit](https://avo.alaska.edu/volcano/akutan) at 54.13308° N, 165.98555° W as a common vent proxy. The [AVO event account](https://avo.alaska.edu/eruption/akutan-cfe-akutan-tephra) reproduces the stratigraphy and age argument of [Waythomas (1999), pp. 141–161, Table 1 and Figs. 3–4](https://doi.org/10.1007/s004450050268). Six underlying soils give a reported weighted age of 1,723 ± 36 radiocarbon years BP, calibrated there to about 1,611 years BP (AD 339). Retain the rounded field label “Akutan 1600”. See also [Richter et al. (1998), Table 2 and unit descriptions](https://avo.alaska.edu/pdfs/cit924.pdf) and [Waythomas et al. (1998), Figs. 3 and 14 and p. 26](https://avo.alaska.edu/pdfs/akutan_haz_text.pdf). The older 5,200-year estimate from organic material below a flow gives a maximum age. Keep the older Reef Bight/Nateekin eruption (~8.7 ka), Makushin Driftwood, Okmok II and historic ash separate.

Target all primary fallout. The classic eastern succession comprises a black, inversely graded scoriaceous fall, orange-brown lithic lapilli, silty ash with accretionary lapilli and locally another lithic lapilli bed. Include the precursor ashes in the southwest logs. The units vary laterally. Do not add the regional facies thicknesses or the island maximum of 2 m anywhere. Exclude bombs as individual measurements, agglutinate, currents and overlying lahars even where emplacement was continuous. No thickness comes from an isopach.

The phase keys below describe locally resolved beds, without imposing a correlation to each eastern facies. **Black** denotes the logged black or scoriaceous package. **Basal** and **Veil** denote earlier coarse to medium and fine ashes, split where the logger made finer distinctions. **Graded**, **Middle** and **Top** follow the three overlying lapilli-bearing beds on the southwest flank. **Coarse** and **Fine** retain the order of two less certain couplets. All other distal records remain undifferentiated. No separate fixed phase or package has the eight distinct sites needed for its own SPS map. The 40 readings remain downloadable as field evidence.

## Section accounting

[Alaska DGGS RDF 2026-12](https://doi.org/10.14509/32059), Larsen, Schaefer, Dietterich, Vallance, Rosenkrans, Van Eaton, Wallace, Kleiner and Hatfield, pp. 1–4 and [survey tables](../../sources/unalaska-holocene/README.md), supplies thirteen sections. The report identifies the two Akutan markers on Unalaska, extending the older island-only account. Replay with `python -S -m benchmarks.unalaska_holocene_sources --archive PATH_TO_ZIP`. Match original worksheet rows including the heading. Of 2,344 layers, 25 mention Akutan in the preliminary assignment and four more in descriptions. The [ledger](layers.csv) reconciles all 29 plus six contact or attribution checks. Join station IDs case-insensitively within each log and cross-check the 528 sample records. A missing bed gives no numeric constraint.

| Site or section | Observations and judgment in cm |
|---|---|
| 24MKJFL586 | Layers 2294–2290 from the base give 10 + 1 + 13 + 6 + 35 = **65**. Samples 501–503 support the upper three beds. Both ends meet soil. The highest ash belongs inside the last measurement. |
| 24MKJFL593 | Layers 2330–2324 give 6 + 4 + (1–2) + 1 + 18 + 20 + 15 = **65–66**. Samples 524–525 confirm graded lapilli and a weathered upper bed grading into soil. Infer a complete local sequence from that transition and the change to mottled soily ash beneath the basal ash. Test loss of either end. |
| 24MKJFL592 | The Unalga stream cut preserves 12 cm of coarse ash and fine lapilli beneath 10 cm of black fine ash. Sample 523 covers the lower bed. Its basal contact is reworked. Count preserved fall above that surface only. The continuation in another field log is missing, hence **≥22**. |
| 23MKJFL566 | Check the [sample identity audit](../unalaska-holocene/identities/README.md) before joining C and D. Samples 421–422 and Layers 1953–1952 agree in order, width and field attribution. Both contacts are logged as planar, with no visible soil in the register, although the observer allows a very thin break. Accept (7–8) + 3 once, provisionally. The contiguous 2 cm of ash B has no such attribution and differs chemically. Keep **≥10**, test each bed alone and test inclusion of B. Duplicate probe analyses confer no extra votes. |
| 23MKJFL565 and 23MKJFL557 | At 565 the two proposed correlations (3 and 5) have 3 cm of soil between them. At 557 a 0.5–1 cm soil divides 1 from 1–2. Use **3–5** and **1–2** as envelopes for alternative whole beds conditional on one assignment at each site. Each interval spans a choice, with no claim of intermediate measurements. At 557 infer a distinct lower bed from the texture break to unattributed oxidized ash. Test both endpoints and omit both localities. |
| 23MKJFL580 | The B label and proposed match sit on the 10 cm **soil** header 2139. Samples 483 places B 10 cm below the surface and identifies 1 cm of dark ash, matching 2140 over 30 cm of soil. Transfer only the association and flag it. |
| Other Unalaska logs | Accept individual planar beds between soils at 15MKJRS506, 18MKJRS001, 23MKJFL564, 574, 575 and 24MKJFL587 as complete locally. Preserve tentative assignments at 574 and 587. The vegetation at 2080 establishes the top at 575 despite the order flag. Samples 324–325 confirm 18MKJRS001C. The same exposure is also called 18MAKJV155. Its near-coincident second GPS fix and two ambiguously placed samples add no site. |

The survey also records reworked pods (2197) and a soily lens disturbed at both contacts (2138, Samples 479, Sedanka). Neither retains a defensible primary thickness or a ceiling on the original fall. At Morris Cove, Stations 31 proposes Akutan for young tephra but identifies neither the eruption nor which of two soil-separated ashes (465 and 467) it means. Do not transfer the label across the section.

## Two additional constraints

* **Flat Bight, FB.** [Lubbers, Loewen, Wallace and Coombs (2024), DGGS RDF 2023-26](https://doi.org/10.14509/31091), Stations 3994341 and Samples 109821, 12AKKLW004-5, AT-2600, explicitly codes younger CFE tephra fall. The lower 10 cm was sampled within a black sequence of **1.5–1.8 m**. Preserve the 150–180 cm component range. Upper facies are unresolved, giving a total **≥150 cm**. Use the released non-default NAD83 register at 54.09555, −166.01049. [AVO station](https://avo.alaska.edu/geochem/station/3994341) and [sample](https://avo.alaska.edu/geochem/sample/109821) agree on identity. The live fix differs by about 25 m.
* **Upper Long Valley, LV.** Plank, Stelling and Grover, 05AKTAP-09a, [AVO sample 127071](https://avo.alaska.edu/geochem/sample/127071), [station 5953681](https://avo.alaska.edu/geochem/station/5953681), linked to [Zimmer et al. (2010)](https://doi.org/10.1093/petrology/egq062). In the [AVO Geochemical Database](https://avo.alaska.edu/geochemsearch/search) select Akutan, whole-rock, export CSV and read Sample Description. The sample spans the lower 20 cm of the named scoriaceous fall. Only **≥20 cm** follows. The station map confirms the non-default fix 54.16622, −165.94875. Adjacent sample numbers do not establish shared contacts.

Credit the State of Alaska, DNR, Division of Geological & Geophysical Surveys for both raw releases, and AVO and the original investigators for station and sample data. These independent selections, joins, correlations, conversions to cm, bounds and models carry no state endorsement. The [provenance record](provenance.json) pins the public downloads and derived tables. Only numerical observations, original commentary and derived products are distributed here.

## Locations and preservation

Use the stations' handheld NAD83 coordinates as WGS84 proxies. Decimal precision supports cross-checks. Each multi-bed sum comes from one physical log with one fix. No separate phase maps needed registration. Check the station distribution against Fig. 2 on p. 3 of RDF 2026-12 using the [17 affine controls and rendering instructions](../makushin-driftwood/README.md#field-logs-201124). The ledger gives predicted pixels and distance to the nearest red symbol group. This tests consistency, without identifying an unlabeled point as a new site.

Nine of the thirteen accepted DGGS 2026 fixes lie within 1.2 pixels of a group. Four need qualification.

* The map does not resolve 23MKJFL566 or 575 at their fixes. The nearest groups are 9.8 and 16.0 pixels away, near other stations. The field descriptions place them on the Makushin–Nateekin divide and northeast of Table Top Mountain, respectively.
* Southwest flank 24MKJFL593 is 27.9 pixels from the nearest group at 586. Distinct coordinates, section headers and sampling sequences support separate sites. The southern valley 24MKJFL587 above Three Island Bay projects off the lower edge.
* Keep the field coordinates. All 15 stations plot on land at full and high GSHHG resolution. The intermediate coastline loses the Unalga stream cut. The labeled survey point, island name and two finer masks support retaining it.

## Search, 27 December 2026 UTC

I checked the [AVO bibliography](https://avo.alaska.edu/volcano/bibliography/akutan), eruption accounts, [DGGS catalogue](https://dggs.alaska.gov/pubs/keyword/akutan), Crossref, DataCite, the available paper collection and AVO whole-rock and glass records. Searches included “Akutan 1600”, “Akutan tephra”, “Akutan CFE”, “Reef Bight”, “96CW78 96CW85”, “05AKTAP-09a”, “Akutan Unalaska Unangax̂ Unalax̂ska ash soil and peat”, “Dutch Harbor Amaknak”, “Chester Lake”, “Bering Sea sediment cores IODP U1339”, “Акутан тефра Алеутские острова колонки донных осадков голоцена” and “Уналашка вулкан Акутан пеплопад донные осадки Берингово море”. English is the language of these field reports. I also tried Unangam place names and Russian terms for the wider receiving region.

* **Source and eastern flank.** Richter Table 2 locates dates at Broad Bight, Hot Springs Valley, Hot Springs Bay coast, Flat Bight, Long Valley and Akutan Harbor. The hazard report describes widespread fall up to 2 m. Neither gives a thickness for each dated soil. The AVO excerpts distinguish twelve sections and regional component ranges. The later examination below resolves Waythomas Fig. 3. The original 2005 Long Valley log remains unresolved. Compare their section marks against the current sites before adding a reading.
* **Older material.** Inspect Samples 208–219 including 12AKKLW010–012 and 14AKKLW003, 012, 013 and 016. The 25 and 15 cm windows at 011 are within one 45 cm bed. Unit G at 013 includes the older CFE reference AT-3331. AT-2600 and AT-3331 differ in median glass FeOT (~11.7 and 8.6 wt% after dividing each analysis by its total and multiplying by 100, eight analyses each). Several brown falls resemble the older composition. The 40 cm bed at 012 has closer iron content but lacks a unique event tie. Exclude its separate current deposit. Do not promote a chemical resemblance alone to an age. Check [Coombs and Jicha, Table S1 and supplemental figures](https://doi.org/10.1130/B35667.1) for Reef Bight and the caldera rim. Clast dimensions at 12AKMC034 and 12AKBJ009, rim agglutinate and lava thicknesses do not measure fallout.
* **Geochemical archives.** The Akutan whole-rock query returned 420 rows including repeated analyses. RKAK-1 near Akutan Harbor and 05AKTAP-14 at Hot Spring Bay give clast sizes. 96PS-16 records a level roughly 50 cm below the top of black scoria near Lava Point. [Station 5992251](https://avo.alaska.edu/geochem/station/5992251) has the default summit location and lacks an event assignment. Keep that possible component bound unlocated. The eruption-filtered whole-rock results repeat 12AKBJ010 without a bed width. The two glass results include a generic Kodiak KG composite (conflicting ages several millennia too old at OB-01 and OB-03) and Eclipse Icefield Core 3 F 1991-P1, with no usable 1.6 ka bed.
* **Receiving basins.** I checked the peat and soil logs, lake and bog queries, archaeology, [Unalaska mafic tephra abstract](https://doi.org/10.1130/abs/2019AM-341038), [Aleutian and Bering Sea tephrochronology](https://doi.org/10.36934/tr2021_250) and [Bering Sea drilling records](https://doi.org/10.1016/j.quaint.2012.07.094). Access to the latter two was limited to metadata. Direct Expedition 323 access failed and some bibliographic searches were rate limited. I found no defensibly correlated, measured bed to add from a cruise, borehole or offshore core. The seaward edge remains open.

### GeoPRISMS register and source recheck, 27 December 2026 UTC

I retrieved [Plank, Rasmussen, Stelling and Roman (2020), version 1.0](https://doi.org/10.26022/IEDA/111584), [EarthChem 1584](https://ecl.earthchem.org/view.php?id=1584), CC BY-SA 4.0. File `1584-7_AkutanGP2015to16samples.pdf` matches the catalogue SHA-1 `865beef6d89b8604bdd8afa31e3cbacdfcbbec66`. The p. 1 map, annotated exposures and sample descriptions give the following leads. Seven [IGSN records](https://doi.org/10.58052/TAP00004U) TAP00004S through TAP00004Y resolve to three positions, each confirmed across its subsamples.

| Pages and samples | Evidence and decision |
|---|---|
| 2, AK15-DJR-64 A, E, G, above Akutan village (54.14649, −165.78523) | G is a few centimetres of lapilli ash. The 0.5 cm reddish layer separates it from E. A contains soil and only a tentative tie to TAP-18A. No dated younger caldera tie. |
| 3, [65 A and C](https://doi.org/10.58052/TAP00004V) (54.13209, −165.85989) and [66 A and B](https://doi.org/10.58052/TAP00004X) (54.13030, −165.84958) | The harbor trenches at 65 show mixing, lateral pinch-out and likely reworking. The dark cut-bank beds at 66 are mostly soil. No event assignment. |
| 4, AK16-TAP-Core1–6, Open Bight Lake | The 25–50 cm measurements describe core lengths. At CO-3 the upper 14 cm postdate 1950 by caesium dating and 8–9 cm is the position of a possible 1962 ash. Basal coarse lapilli lack an age and a discrete thickness. Dark intervals could include stream sediment. |
| 5–8, AK16TAP92–96 | Cone grabs and a rim mound give no field width of the younger caldera layer. At 54.15030, −165.99866, [96](https://doi.org/10.58052/TAP000053) is a roughly 10 cm black lapilli bed about 15 cm below the surface. The top 5 cm sampled as 95 is separate. No age identifies either as the target. |

These 2015–16 observations do not extend the [2005 sample](https://avo.alaska.edu/geochem/sample/127071). Its description still specifies the lower 20 cm. Waythomas sections 78 and 85 have overlying lahars in the [AVO excerpts](https://avo.alaska.edu/eruption/akutan-cfe-akutan-tephra). Neither is explicitly equated to that sample. I rechecked [OFR 98-360, pp. 15 and 26](https://avo.alaska.edu/pdfs/akutan_haz_text.pdf) and [plate 1](https://avo.alaska.edu/pdfs/akutan_haz_plate.pdf). The harbor bomb diameters and regional thickness statements supply no specific bed width there. The plate shows hazard probabilities. At the time, Springer access to the 1999 paper and Fig. 3 failed, and the [AVO bibliography entry](https://avo.alaska.edu/explore/reference/186) and OpenAlex provided no full text. Searches of the available paper collection, Crossref and DataCite for “05AKTAP-09a”, “AK15DJR64G”, “Open Bight Lake” and “Уналашка Акутан Алеутские острова колонки донных осадков тефра голоцен” produced no additional dated section. OpenAlex keyword follow-ups were rate limited.

**23MKJFL566.** In the [survey workbook](../../sources/unalaska-holocene/README.md), match A–E by field identifiers and sample rows 419–423. Keep one copy per literal vector from SiO₂ through original total within each specimen. B, C and D give respectively 33, 17 and 19 distinct vectors. Median SiO₂ / FeOT in normalized wt% is 60.59 / 6.96, 56.82 / 9.71 and 57.31 / 9.43. C and D are compositionally closer to each other on these measures, but this cannot date a contact. The field log lists the 15 cm soil above D, 2 cm below B and no measured soil between C and D. The sample observer's caution at 422 still applies. Retain the existing conditional ≥10 cm and the single-bed alternatives below. A documented intervening soil would require reopening the sum.

## The 1996 survey in Waythomas (1999)

**31 December 2026 UTC.** I inspected all 21 pages of [Waythomas, Bulletin of Volcanology 61, 141–161](https://doi.org/10.1007/s004450050268), including the original map, sections, photographs and Table 1. The [reading ledger](waythomas.csv) adds **13** physical sections. Figure 3 on p. 144 has twelve filled circles labelled in cm. Its legend example repeats 175. The Hot Springs Valley section on p. 155 supplies a further measured log. The author's “at least 12” is consistent with additional exposures. [Reef Bight 61/76](../akutan-nateekin/README.md#the-dated-reef-bight-bluff) is older.

Table 1 on p. 146 records ages of soil organic matter beneath the younger deposit. I matched the six laboratory numbers to [Richter et al., OFR 98-135, Table 2, p. 12 and plate](https://avo.alaska.edu/pdfs/cit924.pdf#page=16). Its map numbers 1–6 identify 96CW59-1, 65-4, 67-1, 81-2, 85-2 and 94-3, respectively. Neither table gives surveyed coordinates or an inventory of thicknesses. Retain the printed field values at 59, 81 and 85, the other site labels from Fig. 3 and only the missing fields from the logs. No chronological interpolation was used.

| Section or mark | What the section supports |
|---|---|
| W85, W78 | The northern, down-valley dot in Long Valley is 85 (100 cm over dated silt). Fig. 6 marks erosion at the contact with runout, so use **≥100** despite the general description of conformity on p. 144. The upstream **>50** plausibly identifies 78, the other in-place fall in Fig. 6. The log is schematic at that scale and cannot improve this floor. Preserve LV separately, 884 m from 85 and 1.49 km from 78. The 2005 lower 20 cm sample has no shared section number. |
| W81 | The p. 149 description and Fig. 3 agree on 2 m at Flat Bight. Fig. 9 shows a sharp basal boundary on soil over older fine ashes and an erosional upper boundary below lahar. Use **≥200**. The 2012 FB black unit register lies 489 m away, with different coverage and no evidence for transferring either contact. |
| W49, W87, W59 | At the head of Broad Bight the **>200** dot lies on a drainage line. In Fig. 12 the lower black primary bed at 49 occupies about two metres at the bottom of the drawing. The possibly reworked overlying brown and black gravel and the higher ashes add nothing. The **>150** mark matches 87 where the fall extends to the base of the log. The 1150 ± 50 radiocarbon date relates to runout. For 59 accept the text's **100** between sand units (p. 153). The 3–5 cm figure in that column is bomb diameter. |
| W67 | The Hot Springs Bay coastal mark **175** matches the locality of GX-22621. The photograph in Fig. 4 illustrates the coastal sequence. Infer local completeness from the soil and unqualified field total. The top has weaker evidence than at 59. |
| W65 | In upper Hot Springs Valley the only complete named section in Fig. 13 has a soil base (GX-22620, 1530 ± 85 radiocarbon years BP), three facies with gradational internal contacts and an abrupt top under debris flow. No phase boundaries can be read separately. Use the **200–260 cm** graphic envelope described below. It overlaps the round regional 2 m maximum only at its lower edge. Treat this as the least secure total. The section is about 1.7 km from W49 and about 2 km from W67. |
| WH20, WH15, WH30, WHS, WE10 | The eastern field survey explicitly labels the thickness of the marker, separating bare numerals from five open minima island-wide. Infer whole local beds for 20, 15 and 30 despite unknown contacts and retain **>20** on the southern shore and **>10** to the east. The dated Harbor sample GX-22628 at 94 is a possible repeat of the southern observation. Neither its locality name nor the age adds a further Harbor bed or justifies a unique join. |

### Other marks and logs

* **Symbols.** The eastern square at (1407,638) next to 9 has no circle key. It is consistent with the 9 cm bomb in the inset near 12 km. Keep it unassigned. Stars, from west to east at approximately (307,755), (324,785), (359,466), (463,970), (550,750), (633,693), (708,661), (727,1124), (836,442), (858,528), (870,598), (919,538), (947,696), (1117,759), (1312,818), (1502,874), (1557,588) and (1740,846), give bomb sizes only. In particular the western >50 is a star. The upper Broad Bight >200 and Flat Bight 200 have round points. The black squares in the scatterplot repeat bomb observations.
* **Lava Bight.** Fig. 8 also labels Akutan tephra at 83 above older Sea Lion Rocks lava, near (231,228) on the 1320-pixel rendering described in the older audit. Keep this western occurrence. The narrow strip at the column top has no readable quantitative scale for this bed. At 2600 pixels the strip is about 12 pixels high on a 154 pixel/10 m scale. The comparable thin strip at 61/76 is about 9 pixels, which would give 58 cm against the author's 10–20 cm. The thin units are exaggerated. No sample tie identifies 83 with 96PS-16 or 12AKKLW012.
* **Other sections.** Figures 5–6 give reworked material at 109 and no distinct in-place marker at 33–37, 77, 79, 84, 86 or 100. Figures 8–10 give no such bed at 62, 105, 97 or Cascade Bight 41, 41a, 56, 57, 74 and 82. The author explicitly discusses lack of preservation at 97 and failure to find the marker in Cascade Bight. At Broad Bight, 42, 50 and 60 are flow logs. The accretionary lapilli at 68 and black surface beds at 58, 70 and 71 lack a specific fall correlation. Section 64 has the Hot Springs lahar, and the older dated Harbor materials at 43 and 44 cannot be assigned from age alone. No non-detection has a calibrated upper limit.

### Registration and local visual check

Use the 4,437,792-byte PDF (title metadata `01.PRN`, hash in [provenance](provenance.json)). Commands below use the local alias `waythomas.pdf`. The plate, PDF and crops stay private. With a licensed copy, reproduce the unmarked image, numbered overlays and close-ups outside Git. The ledger order gives the numbers. This is a self-check with repeat readings from enlarged native pixels after viewing the complete pages. There was no second independent reader.

```sh
pdfimages -f 4 -l 4 -j waythomas.pdf fig
pdftoppm -scale-to 2600 -f 15 -l 15 -singlefile -png waythomas.pdf hot
pdftoppm -scale-to 1320 -f 10 -l 10 -singlefile -png waythomas.pdf reef
```

```python
import csv
from pathlib import Path
from PIL import Image, ImageDraw
# Run in a private directory containing the renders and a local copy of each
# waythomas.csv named after its slug.
for slug in ("akutan-1600", "akutan-nateekin"):
    rows = list(csv.DictReader(Path(slug + ".csv").open()))
    for panel, file in {"3":"fig-000.jpg", "8":"reef.png", "13":"hot.png"}.items():
        if not any(r["Figure"] == panel for r in rows):
            continue
        src = Image.open(file).convert("RGB")
        marked = src.copy()
        pen = ImageDraw.Draw(marked)
        for n, r in enumerate(rows, 1):
            if r["Figure"] != panel:
                continue
            x, y = int(r["X_px"]), int(r["Y_px"])
            tag = r["SectionID"]
            pen.ellipse((x-11,y-11,x+11,y+11), outline="red", width=2)
            pen.text((x+13,y-22), f"{n} {tag}", fill="red", stroke_width=1, stroke_fill="white")
            box = x-140,y-95,x+140,y+95
            src.crop(box).save(tag + ".png")
            src.crop(box).resize((1120,760),Image.Resampling.NEAREST).save(tag+"-4x.png")
        marked.save("check-" + panel + ".png")
```

* **Figure 3.** Original JPEG object 23, 1954 × 1628, SHA-256 `fef2559acd9d65c1cecc5d8247831d5a5c9c95f371608712ba11eccc6ebbac27`. Use integer approximate pixel centres from upper left, x right, y down. The meridians 166° and 165°45′ W cross the top at (533,10), (1542,12) and the bottom at (527,1622), (1536,1622). Parallels 54°10′ and 54°05′ N cross left at (11,452), (10,1029), right at (1947,456), (1945,1031). Use a small affine deskew of the printed grid. Longitude = −166 + (x − 533 + 0.0036y)/4036, latitude = 54 + 1/6 − (y − 452 − 0.002x)/6912. At W85 (792,466) this gives (−165.9354119,54.1648704). Use the printed degrees as WGS84 proxies throughout. Datum unknown. Tick residuals are under 3 pixels, about 16 m per pixel. Circles span about 12 pixels. W67, WE10, W87 and W59 exceed the inner tick rectangle.
* **Cross-checks.** Render pp. 142 and 154 with Poppler at 1320 and 1300 pixels and turn p. 154 clockwise. For Fig. 1 use −166 + (x − 211)/1292 and 54 + 1/6 − (y − 305)/2244. Point 81 (201,455) differs by 40 m. In Fig. 12 use −165 − 56/60 + (x − 267)/3930 and 54 + 7/60 − (y − 265)/6600 from the two ticks on each axis. Check 49 (370,123), 87 (317,534), 59 (393,555). Differences are 262, 275 and 304 m. These are four held-out diagram comparisons from the same survey. Independent field accuracy remains unknown. Against full GSHHG, W67 and WHS project 342 and 78 m seaward. Keep the observations at their published marks. Shoreline generalization and map registration both matter.
* **Figure 13.** Full unrotated PDF media box 595 × 842 pt. Poppler default media rendering, no crop. Use ticks at x = 686,1372 for 165°53′,50′ W and y ≈ 276,1056 for 54°10′,08′ N. Longitude = −165 − 53/60 + (x − 686)/13720. Latitude = 54 + 1/6 − (y − 276)/23400. The roughly 16 pixel dot at (621,782) gives (−165.8880709,54.1450427), about 4.8 m per pixel. This is 65 pixels beyond the western tick. No independent control. For thickness crop the same page at (240,1370) to (1420,1870). Locally the 0 and 5 m ticks at y ≈ 264,437 span 173 pixels. Bracket ends are around 163 and 242, contacts around 169 and 253. The paired spans give 228 and 243 cm. Allow the differences between bracket and contacts, approximately 71–90 pixels at this line width, and retain only the coarse 200–260 cm range. This measures graphic ambiguity, with no claimed observation error.

### Search and sensitivity

I searched OpenAlex, Crossref and the available full papers for Akutan, Nateekin, “Akutan” “96CW65”, “Akutan tephra” Waythomas stations Broad Bight, Reef Bight Akutan pyroclastic fall, Akutan Nateekin ash Dutch Harbor tephra bog sediment core, IODP 323 U1339 Holocene Akutan and “Акутан тефра Уналашка Алеутские острова керны”. OpenAlex returned the USGS report for 96CW65 and an MIS 5 study at U1339, outside both time windows. No original register superseding the two tables emerged. DataCite timed out and Crossref limited the drilling query. Reopen for a field register, the 2005 Long Valley log, a second local measurement at 65 or a dated offshore bed. These are archive search outcomes only.

The principal reading keeps both later sampled minima, the map's open limits and the observed erosion. The critical comparisons are omission of W49, the graphic W65, the two coastal offsets together and the complete 1996 group. A coherent displacement of a few hundred metres is plausible across Fig. 3. Dropping the eastern sites removes the only direct constraints in much of that sector. The previous survey below records the scale of that dependence before the paper was available.

## Model checks for the previous 15-site survey

The input order, alternatives, four geographic blocks and one eligible quadrant were fixed before fitting. All nested buffer choices failed the six-point training condition. The registered outer-only protocol retained a 4.51 km buffer with interval assistance. The southwest quadrant and outer distance band lack enough training support. The other two untested quadrants are empty. The earlier folds scored minima as exceedances, with fits at their stated floors.

**Geographic mean losses** are 1.439 for measurements, 2.768 for minima and 3.198 for ranges, averaging populated folds equally. All eight exact measurements fall in wide 95% intervals. Block 1 predicts a median 1.82 cm and 97.5th percentile 5.98 cm at 566 against ≥10 cm. Block 3 predicts a median 16.6 cm at Flat Bight and 15.1 cm at 593. The sole directional test is the Long Valley minimum (loss 1.359). No directional measured coverage can be inferred.

The full plate places all stations inside 0.5 cm. The 119 km SSW reach far exceeds the 75 km survey. Intermediate labels separate the southwest bend from the proximal island. At close scale the 64 cm line encloses three observations, while Flat Bight reaches only 105 cm on the map. The map misses the 2 cm bed at 506 and the 10 cm floor at 566. All eight displayed loops resolve without sharp inward bends at 2% chord length. About 38% of volume lies in the 168° bearing gap through the eastern sector. The reported widespread eastern fall is a reason to distrust the smoothly closed eastern contours. The thinning curves and map integrals in that edition had large extrapolation spread.

For each local check below, refit the same SPS predictor with one change, rank the median on 720 bearings and 193 radii and repeat the anchored segmented calculation. The baseline reproduces 0.50466 km³. The 41 runs include it and each individual deletion. Treat the spread as sensitivity, without reselecting the fit.

| Alternative | Bulk km³ |
|---|---:|
| Drop one station at a time | 0.323–0.580 |
| Drop Long Valley / Flat Bight / both / all minima | 0.323 / 0.429 / 0.297 / 0.287 |
| Double all minima as a stress test / raise Long Valley alone to 100 cm / Flat Bight to 180 cm | 0.768 / 0.650 / 0.520 |
| Keep only D / only C / include underlying B at 566 | 0.505 / 0.502 / 0.506 |
| Keep only the 10 cm cap at Unalga / drop both proximal basal ash stacks / omit the weathered top at 593 | 0.449 / 0.475 / 0.479 |
| Take all lower / all upper range endpoints | 0.558 / 0.524 |
| Drop both alternative-bed sites / drop 574, 580, 557 and 587 / also drop 565 and 566 | 0.587 / 0.734 / 0.543 |
| Drop four poorly represented GPS positions / shift those fixes ±1 km in each axis along the NE–SW diagonal | 0.510 / 0.484–0.529 |
| Move vent 1 km in each cardinal direction | 0.409–0.580 |

Keeping only Unalaska yields no supported segmented estimate. Using weaker minima throughout the doubtful stacks (3 at 566, 10 at 592, 50 at 593, 54 at 586, 3 at 565 and 1 at 557) gives 0.463 km³. Establishing a whole Long Valley thickness and retrieving the eastern logs matter more than refining a single distal contact.
