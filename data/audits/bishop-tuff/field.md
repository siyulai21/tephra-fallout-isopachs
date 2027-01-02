# Bishop Tuff in field logs and cores

1 January 2027 · [Section register](register.csv) · [Other occurrences and disputed identifications](archive-sites.json) · [Source hashes](provenance.json) · [Earlier checks](README.md)

The [subsequent western basin check](western-basins.md) updates the Owens, Tecopa, Fish Lake, Columbus and Walker Lake records. The comparisons below preserve the 51-section stage.

The most useful new distal land section is **Ash Wash, 520 km from the source**. Dorsey separates 35 cm of basal fallout from 1.25 m of redeposited sand. The most useful of the four suggested studies is Gee et al. Their paleomagnetic sampling log identifies an additional metre of airfall in the Owens Gorge. Its phase assignment is less secure than the identification of the bed as fallout.

The search included fault offsets, magnetic sampling traverses, vadose-zone exposures, pluvial shorelines, oil and gas wells, paleomagnetic markers, ash aquifers, field-trip road logs and ocean drilling photographs. Cross-checks used sample numbers, old land descriptions, mapped traces, stratigraphic position, glass analyses and polarity. In particular, the thickness of a dated or chemically matched unit may include sediment, several currents or repeated sections.

[![The ten sections and their geographic checks](revision-sites.png)](revision-sites.png)

| Map | Section | Evidence used for the local deposit | Main limitation |
|---|---|---|---|
| 1 | WH03-B | ≥20 cm of F6 | Contacts close to line resolution |
| 2 | WH03-546 | ≥10 cm, within F2–F6 | Single interbed, phase uncertain |
| 3 | I31-SW1 | ≤100 cm | Impure bed on bedrock, conditional retention |
| 4–5 | MB09-1BT, 2BT | ≤85 and ≤105 cm | Overlying sediment samples bound mixed tops |
| 6–7 | ODP1012B, C | 10–25 and 10–24 cm | Photographic contacts, C correlated by stratigraphy |
| 8 | ODP1013C | 3–8 cm | White base, sandy cap and liner patch |
| 9 | D02-AW | 35 cm | Fault cuts the bed locally |
| 10 | G10-GB | ≥100 cm, probably F6 | Approximate thickness and second unsized bed |

## Southern California fault and basin studies

**Coyote Creek.** [Dorsey (2002)](https://doi.org/10.1130/0-8137-2365-5.251), [author copy, p. 258](https://pages.uoregon.edu/rdorsey/Downloads/Dorsey2002.pdf#page=9), Figs. 3 and 6, describes the bed about 110 m up the roughly 400 m Qcs gravel section in the Coyote Badlands. Use the basal airfall as the preserved local fall measurement. The rest of the 1.6 m unit is reworked ash-rich sand containing biotite. The stratigraphy and Brunhes polarity support the tie (pp. 260–261). Keep the suspect Thermal markers at +25 and +80 m separate. Small offsets and a sand dike (p. 262) warrant testing a minimum, but the logged basal division has a reported thickness and no described missing end. See also [Janecke, Dorsey & Belgarde, Fig. 7](https://pages.uoregon.edu/rdorsey/Downloads/JaneckeEtal2010FT.pdf#page=24).

Locate the section at the BA trace crossing AW in Fig. 3, near (314,481) on the page rendered 1,290 px high. Coordinates here and below start at the upper left. The geologic map locates the wash, with no surveyed pin for the ruler. The [PP 1293](https://doi.org/10.3133/pp1293) Table 4 no. 5 fix for ST-RT-3 (33°22′50″ N, 116°24′35″ W, assumed NAD27) converts to 33.380593, −116.410559. It is 62 m from the crossing at 33.380048, −116.410680. Count **one** locality with order 100 m uncertainty. ST-RT-2, ELSI-1 and the mixed Salton section remain separate records.

To replay the registration, render p. 254 at 2,580 px high and select 40 m contour pixels (gray 128) in x 184–1801, y 326–1765. Mask dense areas where the Gaussian-smoothed fraction (σ 7 px) exceeds .44. Halve pixel coordinates. Match to the [Terrarium elevation tiles](https://registry.opendata.aws/terrain-tiles/) at zoom 13, x 1445–1449, y 3287–3291, north up, 256 px per tile. Decode elevation in metres as 256R + G + B/256 − 32768. Start from the 2 km bar (~145 px) and local ground sampling (~15.96 m per elevation pixel). After high-pass alignment, maximize mean cos(2π elevation / 40) along every ninth contour pixel in row order by a similarity transform and bilinear interpolation. Mosaic pixel centres in Web Mercator give

    X = 519.223048 + .863167 (x − 320) − .005669 (y − 498)
    Y = 628.842229 + .005669 (x − 320) + .863167 (y − 498)

Quadrant checks moved the crossing by 7–18 m. Uncertainty in the exact field cut dominates. [Lutz et al. (2006)](https://doi.org/10.1130/B25946.1), Figs. 3, 4, 7A and 11, place a marker at Beckman Wash ~220 m up the Ocotillo Formation. On Fig. 4, at page height 1,310, north is left. Use x 282–699 for 33°17.5′–15′ N, y 205–906 for 116°10′–15′ W and BW near (465,984). The line marks stratigraphic position only. Arroyo Otro shows a correlated position.

**Eastern Ventura Basin.** [Hughes et al., supplement](https://doi.org/10.1130/GSAB.S.17149001.v1), [Fig. S4](https://api.figshare.com/v2/file/download/31710350#page=22), Table S2 and the STL age discussion, reproduce the Transmission Line occurrence from [Levi & Yeats (1993)](https://doi.org/10.1029/93TC00133). The STL burial sample (34.41155, −118.59975) is above the ash. At a page height of 2,100 px the middle of the short dashed ash trace is about 5 px east and 40 px south of the star, at ~72 px/km. The SI5 star 297 px east and 390 px south checks the scale against the table. Retain an approximate trace location with several hundred metres uncertainty. Seek the original face description. The supplement gives no width. This is a different section from [Ventura River Pico-15](README.md#ventura-and-offshore-sample-checks). There PP 1339 reports about 10 cm. The ceiling assumes retention in the marine host. PP 1293's explicit Salton reworking evidence cannot be transferred to Pico-15.

## Owens Gorge and the Volcanic Tableland

**Paleointensity traverses.** [Gee, Yu & Bowles (2010)](https://doi.org/10.1029/2009GC002834), [author text](https://www.researchgate.net/publication/251433859), Fig. 1 and paragraph 17, describe about 1 m of airfall near the 70 m level of GB on the north slope. A thinner bed lies about 20 m below. Keep the reported metre as a nominal minimum for the exposed sequence, omit any numerical term for the second bed and mark F6 ambiguous. A fragment of F6 can be preserved between currents. The 70 and 20 m values are vertical positions and separation. A 75–125 cm stress test below allows for rounding. The GF and NC traverses (361155,4152780 and 345129,4194666) describe ignimbrite sampling without new calibrated fallout.

Fig. 1 gives GB at 353191,4161074 in UTM 11N. Assume modern datum, with a NAD27 alternative at 37.586796, −118.663692. The authors place it **near** B. Under the modern assumption it lies about 0.93 km from the mapped B and 0.83 km from WH521. No common log or identical mapped station was established. Because the registration errors approach this spacing, test removing GB and B together.

**Crowley Dam Road.** Following Gee's reference to site CR leads to [Holt (2000)](https://doi.org/10.7907/8vdb-7r67), [dissertation](https://thesis.caltech.edu/15066/03/Holt_EW_2000.pdf#page=138), §2.5.3, Table 2.2 (Lake Crowley South), Figs. 2.1 and 2.26. The caption explicitly assigns the pumice fall between Ig1Ea and Ig1Eb to F6. At a rendered page height of 2,300 px, the 0–120 m depth axis spans y ~407–1,666. A stippled band near y 1,347–1,380 places the sampled horizon about 91 m down. Its graphic width would convert to roughly 3 m, but there are no drawn contact lines or paired sample depths defining that thickness. The samples constrain an oxygen-isotope profile. The 40 m mentioned in the text is a welding zone.

Gee et al. put GB about 2 km east of CR. Moving 2 km west from GB gives about 37.585° N, 118.685° W, within 0.3 km of WH444 and 0.5 km of WH509. On Holt's Fig. 2.1 at the same page height the CR symbol spans ~36 px, about 2 km on the 10 km scale. The reported direction and map cannot distinguish those cuts. Retain the F6 occurrence with a kilometre-scale display location and no independent thickness. Do not add the width of the stipple to an existing section.

**Ignimbrite assembly.** [Wilson & Hildreth (2003)](https://doi.org/10.1086/378335), pp. 656–657, 662, 664–665 and 667, Table 1 and Figs. 1a, 2b and 7. For the native Fig. 1 image (PDF p. 3, 1,324 × 712), subtract 636 from x on the eastern panel. Calibrate local x 282–653 to easting 350–380 km, y 391–17 to northing 4140–4170 km on the earlier NAD27 grid. B at (311.5,124) gives 352385,4161417. G, H and J at (433,273), (446,300) and (573,366) differ by about 500, 410 and 250 m from 624490, 633468 and 733421. Allow 600 m. Do not duplicate A, C, I or H where WH444/509, WH521, WH368 and WH632 respectively are plausible overlaps.

* **B.** Extract the 1,947 × 2,470 monochrome image on PDF p. 10. In Fig. 7B the F6 band between Ig1Ea and Ig1Eb near x 753 has ink at y 459–460 and 462–464. The 0–180 m axis from y 858.5 to about 66 gives 4.4 px/m. Contact centres span ~80 cm but only a single row clears both strokes. Use 20 cm, rounded down from 23. This minimum is conditional on the drawing being to scale. Do not count density symbols. In A (x 120, y 661–662 and 664–665, 4.57 px/m) the same centre estimate is ~66 cm against ~73 at WH444. In C (x 1364, y 573–574 and 578–580, 4.49 px/m) it is ~122 cm against 121 at WH521.
* **546607.** Use the close view, first 642 × 1,246 JPEG on PDF p. 5. Follow the tape along (485 + .175t, 870 + .985t), offset by u × (.985, −.175) for u from −7 to −2. Dark marks near t = 24, 37, 49, 63, 75, 88, 100, 112, 127, 139, 152, 163, 177, 189, 202 give 12.7 px/cm. The other edge (~31, 62, 95, 126, 157, 188) checks inches. At 13.5 px/cm the 135 px interior at y 905–1040 still supports 10 cm. Count only this bed inside Ig1Ea. The timing permits later F2 through F6, coded as one unresolved subset. The nearby currents contribute nothing to the sum.

**Faulted tuffs.** [Evans & Bradbury (2004)](https://doi.org/10.2136/vzj2004.0602), [full text](https://www.researchgate.net/publication/240789720), Figs. 1–3, 6, 9 and 11. The regional 5–20 m Unit A contains multiple emplacement mechanisms. Fig. 2 starts measuring at the overlying Unit B. The middle 15–45 cm beds in a 1.6 m package and upper 40–70 cm beds include transport and scour. At Crucifix the 20–60 cm beds are ignimbrites and 8 m is displacement. [Dinwiddie et al. (2012)](https://doi.org/10.1130/L179.1), Fig. 1 and adjacent discussion, place the faulted deposits in Glass Mountain and reworked material. Flag this earlier report as disputed. At Chalk Cove the 3 m bar on a deformed, oblique exposure does not isolate a pair of normal basal fallout contacts. Horton Creek exposes mixed units. The Borrow Pit exposes Unit B.

For Fig. 1b, page 3 at height 1,340 px, offset the origin by (45,630). Tie Crucifix (553,261) to the later NAD83 UTM 11N location 373683,4142223. A 0.5 km bar spans ~32 px. At 15.55 m/px with north up, log the lithologic section (537,261), Chalk Cove (181,333), Horton Creek (212,403) and Borrow Pit (730,179) as approximate exposure locations. The plotted Chalk Cove position falls west of WH57 despite the textual eastward offset. Horton Creek may repeat an earlier exposure. No extra model stations follow from the sketch map.

**Other near-source checks.** [Hildreth & Fierstein (2017)](https://doi.org/10.3133/sir20175022L), pp. 36–43, stops 13–15 and 19–20, Figs. 27–29. At Chalfant a continuous 5.4 m face and the partial ~3.5 m exposure of F6–9 differ from the face where a 1–2 m bilobate Ig1Eb cuts into F8 under a 65 cm cap. The same 792466 grid occurs for WH21. WH94, ~316 m away, has ≥547 cm. The new pictures do not prove a third independent continuous section or justify transferring 540 cm onto the truncated face. Across the river 4.6 m is consistent with WH24's 4.7 m within ~224 m of the stop. Fig. 29 repeats WH632's 35 cm of F9. At stop 14 the 2 m marks distance to the polarity reversal. The early bed at stop 19 (44 cm beneath Ig1Ea) cannot be separated confidently from WH550. At stop 20 the intercalations near the lake pillars lack calibrated widths. Keep WH16/17 as a composite description, WH640 unresolved, and the 1971 Friends of the Pleistocene Sheridan reprint Fig. 8 exposure a mile south of the surge tank as a trace.

## Great Basin deposits

**Striped Hills.** [Izett (1982)](https://doi.org/10.3133/ofr82582), Tables 1–2, locality 31, groups two places. [Swadley (1983)](https://doi.org/10.3133/i1361), Table 1 and [plate](https://www.osti.gov/servlets/purl/60057#page=9), locates **SW-1**, sample 79G4, on Cambrian rock. At 2,180 px long edge the symbol near (958,672) falls by the NE corner of section 21, T15S R50E, Mount Diablo meridian. Use the NE corner of BLM layer 2 parcel NV210150S0500E0SN210. The layer 3 NE¼ NE¼ centre is ~280 m SW. Izett et al. (1988) Table 5 supports early Bishop glass in the lower part (low La, Ce, Eu and high U). Use the impure metre against the substrate only as a conditional ceiling, assuming retention and enough included sediment to offset thinning. SW-5, 79W61, is in sand elsewhere. [Hoover et al. (1981)](https://www.osti.gov/servlets/purl/59625), p. 18, describe reworked lenses in Q2e. Do not transfer the metre there.

**Lake Tecopa.** [Martin & Bindeman (2009)](https://doi.org/10.1016/j.epsl.2009.03.005), pp. 108–109, Fig. 2, Table 1 and §4.1. Use the [seven graticule positions](README.md#newly-located-reports). The sharp glass-rich base (>95% glass) and shift from ash (>90%) into ash-bearing sediment (10–30%) give a local upper bracket at just two profiles. The last ash and first sediment heights at 1BT both round to 0.8 m. At 2BT they are 0.7 and 1.0 m. Add half a 0.1 m reporting step to the sediment heights. The resulting 85 and 105 cm limits assume the primary fall remains within the package and secondary material offsets net compaction. Cross-bedding, import or export preclude a positive floor. The two different sample ladders support distinct sections despite the map uncertainty. Omit either in turn to test this. The regional 1–1.5 m and composite Fig. 3 do not supply widths at 3–6 or 12BT. No added station for Izett 8.

**Tecopa sections.** [Larsen & Olson (2019)](https://doi.org/10.1130/2019.2536(17)), pp. 343–344 and the [full-size logs](https://doi.org/10.1130/2019405), Figs. 2–4, can be checked against Larsen (2008), [Plate 1](https://doi.org/10.1130/GES00152.SP1), [Plate 2](https://doi.org/10.1130/GES00152.SP2) and [Fig. 4](https://doi.org/10.1130/GES00152.1). The [site record](archive-sites.json) transcribes the printed positions and gives section heights in metres above each local base. I assumed a modern datum. The coordinates locate columns, with no independent fix for each exposed bed.

* LT-1 occurs on both transects. The 14 m level marks deformed ash beneath a tufa pillow, and the 13 m in the discussion measures the separation to younger gravel. At LT-10 the dotted projection passes near the thin ash at 3.5 m. Its tie is tentative. Fig. 7D shows the younger Lava Creek B at 11–11.5 m.
* LT-8B lies about 62 m from the mapped 1BT position. The column starts **above** the Bishop line. The adjacent LT-8 has a separate, provisional identification on the 2008 plate. The 2019 authors place LT-8 outside the lake at this time. Retain that alluvial occurrence without moving 1BT.
* LT-2 and LT-4 show apparent packages about 1.7 and 1.5 m thick, respectively. At LT-2 the dashed top falls below the next exposed beds. LT-4 has poor exposure on both sides. At LT-4B, LT-6, LT-6b, LT-7 and LT-9C the marker is cross-bedded, altered, near a section end or partly covered. The earlier description of altered LT-6B at 19–24 m conflicts with the 12 m LT-6b log. I kept the 2019 labels separate. Larsen documents both additional ash supplied by density flows and postdepositional mineral growth. No paired primary contacts or sample brackets like those at 1BT and 2BT establish retention through these gaps. The logs support neither a positive primary minimum nor a ceiling on the original deposit.
* [USGS PP 1293](https://pubs.usgs.gov/pp/1293/report.pdf#page=24), pp. 18–19 and Tables 3–4, gives **47–52 cm above the base of Lava Creek B** for 38c. The white ash resembles Long Valley glass. The authors allow a younger eruption or recycled Bishop. Use the Teco-4 parent position, 35°58′16″ N, 116°16′28″ W, converted from assumed NAD27 to WGS84. No separate position or primary Bishop thickness follows.

The older Huckleberry Ridge, 1.25 Ma and Glass Mountain D markers and younger Lava Creek B correlations on these transects remain associated with their own horizons. The Fig. 10 and Fig. 11 elevations supply no widths. For the southern section, seek Olson’s 2014 Memphis field notes or an overlapping intact exposure across the covered LT-9C top.

**Fish Lake Valley.** Reheis, Slate, Sarna-Wojcicki & Meyer (1991), [USGS OFR 91-290](https://doi.org/10.3133/ofr91290), [scanned field guide](https://www.fop.cascadiageo.org/pacific_cell/1991/fop_1991.pdf), pp. 67–89, Figs. 2–4 and Table 1. This is extensive evidence of redistribution.

* McAfee Creek FLV-65/66-MA exposes over 30 m of deltaic deposits. The 6.4 m basal interval has an unexposed base, beds of 10–30 cm, and transport structures. Foresets as steep as 38°, a 3.5 m foreset package and about 70 cm of gravelly topset with channels prevent converting the stack into a primary measurement or ceiling.
* FLV-57-CS and 163-CS are nearshore sand exposures, combined in Fig. 4. The 15 m package includes sorted pumice. In the sinter at 148A-CS, Glass Mountain D remains possible. The altered 148-CS sample lacks a match. FLV-179-EP more likely represents Huckleberry Ridge. Table 1 comparison material includes Gilbert Summit, Owens, quarry, Tecopa, Arches and Onion Creek. Repeated analyses do not establish additional cuts.
* Well 2 has two ash beds totalling about 7 m in 13 m of sand and clay. The southern 2–3 m ash or gypsum reports at wells 7–8 and the possible misidentified gypsum at well 9 are unverified. Retain the companion unplotted report south of Oasis in text. Mixed ages and reworking leave no defensible primary bound.
* Registration on the 1,160 px high Fig. 2 page uses c = (x − 322 − .005(y − 139))/444, longitude = −118.25 + .5c, latitude = 38 − (y − 333 + 4c)/1126. The marginal controls span 118°15′–117°45′ W and 38°–37°30′ N. Read the four surface symbols in the order above at (473,743), (621,493), (626,461), (550,493) and wells 2, 7, 8, 9 at (478,537), (606,846), (621,880), (661,922). Allow ~1 km. The road log (p. 7) describes several metres at Gilbert Summit FLV-4-WP in a narrow eroded paleovalley with stream gravel. The [1993 map](western-basins.md) resolves the earlier three-symbol ambiguity. The White Wash Badlands description (p. 62) also indicates episodic reworking. Preserve these reports without assigning thickness to a point.

**Great Salt Lake.** [Moutoux (1995)](http://hdl.handle.net/10150/191347), pp. 2, 4–6 and 13, Tables 1–2, Fig. 4 and Appendix E. Match the Amoco names and well letters to the [Utah DOGM surface locations](https://gis.utah.gov/products/sgid/energy/oil-gas-wells/). The author correlates Bishop in all five wells. Keep both depth series. Their differences are shifts between cuttings samples and picks in the correlation, with no resolved top and bottom in either series. Neither gamma response nor the interval between picks establishes bed width.

| Well | API | Sample ft | Shards | Similarity | Appendix E ft |
|---|---|---:|---:|---:|---:|
| Bridge L | 4300330010 | 1110 | 2 | .80 | 1130 |
| Carrington Island H | 4304530006 | 570 | 18 | .91 | 595 |
| East Gunnison P | 4300330016 | 730 | 20 | .98 | 715 |
| Indian Cove I | 4300330002 | 920 | 2 | .83 | 920 |
| South Rozel J | 4300330007 | 540 | 14 | .97 | 560 |

Prioritize East Gunnison and South Rozel for independent core records. Keep the two-grain matches particularly tentative. Separately, [Oviatt (2023)](https://doi.org/10.31711/ugap.v51i.133), Table 2, p. 9, fixes the 1970 Burmester collar at 40.65, −112.45 (SE¼ sec. 7 T2S R5W). Overall recovery of ~90% leaves the [86 versus 95.5 m conflict](README.md#newly-located-reports) open. The location replaces the quadrangle centre.

**Western Nevada.** [Reheis et al. (2002)](https://doi.org/10.5479/si.00810274.33.1), Tables 1–3, Figs. 3, 15–16 and 21, and [Reheis & Phillips (2010)](https://www.fop.cascadiageo.org/pacific_cell/2010/FOP2010guide.pdf#page=58), Fig. 1. Carry the following as reports, with location limits where needed.

* North of Thorne Bar, Walker Lake, EL-21-WL occurs in silty sand with fish bones. The crosses mark a horizon within ~1.5 m of host sediment (33 px at 112 px per 5 m). Glass Mountain is a competing tie. On Fig. 3 p. 57, PDF p. 60 at 1.59 px/pt, calibrate x 225–347 between 118°39′–38′ W and y 240–393 between 38°43′–42′ N. The section symbol is near (316,286).
* [Published coordinates](western-basins.md) supersede the following registration at TB00-04. The trench has reworked probable Bishop glass at 0.5 m depth. For Fig. 1B (2010), height 1,120 px, x 107–467 spans 118°39.6′–37.4′ W, y 562–874 spans 40.8′–39.4′ N and the marker is near (383,617). Use 38° per Fig. 1A and the 2002 map in place of the printed 37°. The McGee Wash EL-20/58 records favor Glass Mountain.
* At Lone Tree Mine EL-78-LT occurs in gravel matrix. Lower EL-76A-LT is a weaker candidate. Use the centre of the Table 1 locality extent (40°50.3′–58.0′ N, 117°04′–12′ W) only for regional display. Near Schurz, Izett 28 is JOD26 in cobble gravel (10 cm, NE¼ NW¼ sec. 24 T12N R28E, ~6.5 km south). The [road log and distance check](western-basins.md#schurz-and-the-other-walker-lake-exposures) favour a single mixed beach exposure.
* Northern Columbus pit 29068501 has impure probable Bishop, possibly redeposited much later. The printed longitude range 118°56.9′–57.8′ W conflicts with the basin location. The [Rock Hill check](western-basins.md) now places the area approximately. At Clayton Valley, D77-2D at 175 m depth tentatively identifies the ash aquifer. The regional maximum of 10 m and the 100–300 m drilling depths do not give the thickness at that hole.

**Death Valley and adjacent fans.** [USGS OFR 01-51](https://doi.org/10.3133/ofr0151), C1 stops 2 and 5, Figs. C1-2 and C1-6. Cairn Canyon extends laterally for 30 m. The ~3 m at Ash Canyon describes glass-rich sands at a faulted site. Preserve the repeat exposure and the outcrop in conglomerates without summing them. UTM 11N stop positions (521770,3989210) and (521797,3990006) are vicinity estimates on assumed NAD27. Chapter A2, Fig. A2-7, questions the Lake Rogers Canyon assignment (>1.2 Ma possible) and allows Bishop as a competing assignment in Slot Canyon. The [2005 Pacific Cell guide](https://www.fop.cascadiageo.org/pacific_cell/2005/FOP_2005.pdf) records Qoa fan ash at the Hump, airfall low in Qoa west of Ibex Pass and tentative Qa1 ash at Yucca Mountain. None gives a calibrated primary width. The [2026 guide](https://www.fop.cascadiageo.org/pacific_cell/2026/2026_pac_cell_FOP_guidebook.pdf) groundwater source interpretation adds no direct thickness.

## Offshore sections

Revisit the [shipboard section and geochemistry crosswalk](README.md#two-california-borderland-stations). The visual core descriptions identify the units. Use the photographed ruler at each section to recover contacts. These are interpreted ranges for the local bed, conditional on retention and absence of strong net focusing. There is no correction for compaction. Coordinates follow Table 2-CD even where absolute navigation uncertainty exceeds hole spacing. Distinct physical holes can sample the same depositional event. They supply only two widely separated geographic controls.

Extract the first native JPEG from each core plate. Calibrate depth linearly between the given y ticks. To check color breaks, take the median of each RGB channel across x − 19 through x + 20 at each scan line, then the mean of those medians in each whole-centimetre bin using rounded pixel edges. Values below are approximate red-channel levels on 0–255. Use the surrounding lithology and logs to identify the layer. Brightness alone is not diagnostic.

| Plate and section | x, y calibration | Contact evidence |
|---|---|---|
| [1012A 7H-1](https://www-odp.tamu.edu/publications/167_IR/CORES/1012A7H.PDF) | 212, 522–852 = 60–100 cm | Check the logged 76–96 cm bed. Red 64 at 60, 83 at 76, 101 at 84, 40 at 96. Keep the measured 20 cm once. |
| [1012B 6H-6](https://www-odp.tamu.edu/publications/167_IR/CORES/1012B6H.PDF) | 630, 521–852 = 60–100 | Top 70–80 (79 to 103), base 90–95 (108 at 84 to 68 at 90). Glass-rich samples at 88 and 90 and the susceptibility low support the tie. Inner 90 − 80, outer 95 − 70. |
| [1012C 6H-7](https://www-odp.tamu.edu/publications/167_IR/CORES/1012C6H.PDF) | 718, 191–521 = 20–60 | Top 30–38 (56 to 90), base 48–54 (94 at 40, 69 at 48, 54 at 50). Paired colors and 56.62–56.86 m composite depth support correlation. Inner 48 − 38, outer 54 − 30. |
| [1013C 6H-5](https://www-odp.tamu.edu/publications/167_IR/CORES/1013C6H.PDF) | 546, 347–678 = 40–80 | Red 150, 170, 196, 182, 82 from 51 through 55. White vitric base 52–55, gross interval 47–55 including sandy top. Require an intact basal division despite the patched liner. |

At 1013A, keep the [broken-liner section](https://www-odp.tamu.edu/publications/167_IR/CORES/1013A6H.PDF) as a separate observation only. The transfer affects sections 4–7. Its 7 cm and the intact B hole's 7 cm support the correlation. Never extend A or B using the sandy top of C. The impact of assuming a coherent basal fall at C is unusually large.

## Additional sampling localities

The [archive](archive-sites.json) separates mapped reports from the 51 fitted sections. The following checks add 41 reports. Some may revisit the same outcrops. Their locations and duplicate risks matter for finding original sections.

### Tecopa sample series

[Contamine et al. (2025)](https://doi.org/10.1029/2025JB031425), §§2 and 3.1, Figs. 1–2, and [Data set S1](https://doi.org/10.5281/zenodo.16562594), Feuil1, rows 54–83. Convert the four published degree, minute and second fixes to decimal degrees with O (ouest) west. Retain sample prefixes from the 2022 campaign. Comparing each fix with both earlier map estimates gives the following offsets.

| Series | Distance to MB09-1BT / 2BT (m) | Evidence in columns A, B and J |
|---|---:|---|
| 22-1BT | 59 / 351 | 67% and 58% ash at 6.40 and 6.90 m |
| 22-2BT | 193 / 255 | Ash rises from below 2% at 5.90 m to 63% at 6.05 m and reaches 71% at 6.95 m. Still 16% at 8.15 m and 8% at 10.15 m |
| 22-ABT | 198 / 173 | 69% and 64% at 6.40 and 6.90 m, declining to 1% at 12.40 m |
| 22-BBT | 1,107 / 1,376 | 10%, 48% and 6% at 5.95, 6.15 and 8 m |

The authors describe a sharp basal rise and about a metre of Bishop ash in a **synthetic** section assembled across outcrops. They also describe redeposition over several metres above it and possible loss of glass through alteration. A sample spacing can include sediment. Using it as a minimum or treating the uppermost glass as the original top would bias the inferred thickness. The close 1BT match is consistent with reoccupation within map precision, but no common sample ID or paired contacts establish that. Keep both original MB09 positions and ceilings. Rows 87–88 are below-bed samples from 22-3BT without a separate fix. LCT and HRT series represent other eruptions.

### Stoneman Lake

**What the core preserves.** The strongest evidence is [Staley (2018), Appendix VIII, p. 121 and Appendix IX, pp. 149 and 198](https://digitalrepository.unm.edu/eps_etds/249/). The 31 cm in the account on p. 49 rounds the thickness of a deformed package in 1A. The logs distinguish the lens from the package. Depths below are centimetres on the composite scale. Do not add parent units to their parts.

| Hole and unit | Top–base | Width | Core description |
|---|---:|---:|---|
| 1A 11.3.1 | 3178.5–3203.5 | 25 | Overlying debris flow with tephra lenses, about 30 cm in the text |
| 1A 11.3.2a | 3203.5–3209 | 5.5 | Small lenses in slumped debris |
| 1A 11.3.2b | 3209–3219.5 | **10.5** | Slumped tephra lens |
| 1A 11.3.2c | 3219.5–3234 | 14.5 | Small lenses in slumped debris |
| 1B 11.3 | 3193–3245 | 52 | One debris flow with rip-up clasts of underlying sediment and no discrete bed |

The lower flow in 1A spans 5.5 + 10.5 + 14.5 = 30.5 cm. The full disturbed interval spans 55.5 cm. Appendix III (p. 87) reverses 1A-21C-1, which was imaged upside down. Section 153 cm is at 31.625 m and 80 cm ties at 32.355 m. Thus the label 112 cm corresponds to about 32.035 m on that alignment. The sheet heading, sample labels and alignment identify drive 21C despite the 18C reference in the sheet note. In 1B the tie at 65 cm on p. 87 differs from a simple addition to the printed 31.80 m top of 20C-1. Use the hole-specific descriptions. Neither the 111% (1A) nor 119% (1B) drive recovery is a bed correction.

[Staley (2023), pp. 11, 23 and 35](https://digitalrepository.unm.edu/eps_etds/351/) correlates the 30 cm marker at 32.35 m to Bishop by glass chemistry and stratigraphic order. Three regional ashes have similar major elements. The marker age is assigned. Fig. 8A explicitly shows slumped tephra below the upper flow, and the discussion allows erosion. The lens could include imported or folded ash. The disturbed base and ripped-up lake mud allow local loss even across both flows. Neither 10.5 nor 30.5 cm supplies a floor or ceiling. The absence of a separate bed in 1B supplies no detection limit. To reopen, seek an intact basal contact and top in another drive, or a section outside the fan with local retention demonstrated. The nearby 8 cm possible Sugarloaf marker in 12.3.4 and the younger Early Rhyolite and Lava Creek B lenses remain separate.

**Locations.** The published 34.7790° N, 111.5185° W represents the lake. For display use the white drilling symbols in Staley (2023), Fig. 1B. On leaf 31 crop (117,292)–(470,533) pt at 4 px/pt, origin upper left, right and down, first centre (0.5,0.5). For longitudes 111.525, 111.517, 111.508 and 111.500° W the x ticks are 233.5, 521.5, 810.5 and 1099.5 at y=42 and 228.5, 517, 805.5 and 1094.5 at y=906. For latitudes 34.783 and 34.775° N the y ticks are 370.5 and 715.5 at x=33 and 377.5 and 721.5 at x=1300. Fit each printed axis by least squares against (x,y,1), assuming WGS84. Rounded ticks give up to 28 m residual horizontally and 1 m vertically. The reconstructed centres (389.5,439.5) and (407.5,462.5) give 34.7814° N, 111.5205° W and 34.7809° N, 111.5200° W. At about 2.65 m/px the 12 px symbols cover roughly 32 m.

The 2018 Fig. 2A check (leaf 16, crop (81,63)–(535,555) at 2 px/pt) uses section 9, T16N R8E, Gila and Salt River meridian. Use the [BLM layer 2](https://gis.blm.gov/arcgis/rest/services/Cadastral/BLM_Natl_PLSS_CadNSDI/MapServer/2) envelope −111.535,34.775,−111.505,34.795, intersects, inSR and outSR 4326, FRSTDIVID and geometry. Fit the four corners SW, SE, NW, NE at (430.5,400), (794.5,402), (431,32), (797.5,34) to the corresponding corners of AZ140160N0080E0SN090 by affine least squares. Leaving out each corner gives errors of 7–8 m. At (349.5,392.5) and (359.5,404.5) the results lie 58 and 64 m from the newer positions. Both maps place 1B southeast of 1A. The symbols are about 68 and 76 m apart in the two editions despite a reported separation of 30 m. Allow at least 100 m for position. Do not treat them as surveyed collars.

**Influence check.** Apply the primary reconstruction described below to one hypothetical undifferentiated distal reading at the mapped 1A position, 729 km from source. Use unknown phase attribution, complete sections for measurements and ceilings and partial sections for floors. Single and Joint predict 12.21 and 14.24 cm there without using the lake. Rerunning at the published lake reference gives 12.20 and 14.23 cm. Agreement with a lens width would not establish preservation.

| Hypothesis at 1A | Single km³ | Joint km³ |
|---|---:|---:|
| Omit both holes (retained) | 290.37 | 530.51 |
| Measure the reported 30 cm | 329.62 | 541.05 |
| Measure the 10.5 cm lens | 322.33 | 490.68 |
| Lens as ceiling / floor | 296.30 / 309.51 | 497.41 / 546.75 |
| Lower flow as ceiling / floor | 321.10 / 350.59 | 523.32 / 577.06 |
| Both flows as a 55.5 cm ceiling | 289.16 | 528.74 |

These are sensitivity tests only. Adding a site can alter the spatial weighting and extrapolation even when its ceiling exceeds the fitted thickness. The two holes remain in the [occurrence file](archive-sites.json) alone.

### Sappa Formation

[Izett, Obradovich and Mehnert (1988)](https://doi.org/10.3133/b1675), Plate 2, Table 1, locality 27, reports 0.7 m in NE¼ SE¼ sec. 26, T3N R8W and cites [Miller et al. (1964)](https://doi.org/10.3133/b1165), p. 79. At that parcel beside a spillway, measured section 7 has 0.2 ft of hard platy ash under 1 ft of massive pumice-bearing ash in units 3 and 4. Together these give **36.6 cm** apparent ash. Unit 2 is 2.3 ft of ash-free silt. Section 6a on the same page belongs to a different township-range parcel.

Miller's G-2872 (sample 47) belongs to unit 4. Tables 4–5 distinguish this ash from Pearlette. They do not match that sample individually to 66W8 or 71W9. The sharp undulating unconformity under unit 3, fragments in the gradational silt above unit 4 and the later channel cutting through the ash in Fig. 8 allow both loss and import. Keep both gross reports under I27. Neither their difference nor their envelope describes original fallout.

### USGS locality reconciliation

Rechecked [Bulletin 1675 Plate 2](https://pubs.usgs.gov/bul/1675/plate-2.pdf), Table 1 against the [earlier register](README.md#remaining-locality-register). The 37 added map records retain locality numbers prefixed with I. Letters distinguish repeated numbers and described exposures. I31 is the Lathrop Wells sand, separate from I31-SW1. I33 carries both reports at one rounded fix. For I25b the ash parcel specifies R38E but the nearby house description gives R37E. Both I47 parcels follow the printed R22E. Treat these positions as provisional. I7a and I7b are flow material. I1 could repeat WH21 and I2 is near the Horton Creek exposures.

For I30, I32, I33 and I50 convert the printed coordinates directly, with precision limited by rounding and unknown datum. For land descriptions the archive gives the [BLM](https://gis.blm.gov/arcgis/rest/services/Cadastral/BLM_Natl_PLSS_CadNSDI/MapServer) FRSTDIVID and subdivision, inner quarter first. Query layer 3 in EPSG:4326 for the matching SECDIVID suffix, taking the centroid of the parcel or union of all its sixteenths. For I1, I8b, I15, I16, I27, I41 and I48 where lots or missing subdivisions prevent that choice, use the corresponding fractional centre of the layer 2 section envelope. I46 uses the whole section centroid. Positions can be off by hundreds of metres to over a kilometre. The response digest uses the selected layers only, with query fields in the order where (FRSTDIVID in single quotes after the equals sign), outFields (*), returnGeometry (true), outSR (4326), f (json).

Do not duplicate 9 (Durmid), 12 (Chaney Hill), 14 (Anza), 17 (near ST-RT-3), 20 (Ventura pair), the two 43 entries (Saltair and Burmester), 49 (Friant) or other fitted records. Retain the separate Durmid-area correlation 9b provisionally. See the following crosswalk for provisional locations and conflicts.

### Tracing Figure 12D

On 1 January 2027 we compared [Sarna-Wojcicki & Davis (1991), pp. 110–112](https://doi.org/10.1130/DNAG-GNA-K2.93), including the caption on p. 110, with [Izett et al. (1988), Fig. 1 and Plate 2, Table 1](https://doi.org/10.3133/b1675). The circles in D mark a selection of occurrences. The authors expanded and modified the 1988 map. Only DSDP 470 is named among the distal dots. The [36 picks](figure12d.csv) cover visible sites and groups of touching symbols. The source star obscures the proximal cluster. Shading supplies no observations. Read the associations as hypotheses checked against geography and stratigraphy. The following six additions to the archive leave all 51 quantitative sections unchanged.

* **San Francisco Peninsula (SD91-MERCED).** The western dot is consistent with the upper marine Merced Formation. [Sarna-Wojcicki et al. (2021), p. 431, SN 28 and Fig. 25](https://doi.org/10.1130/2021.1217(16)) describe river-transported shards at and above the shift to Great Valley detritus and explicitly report no discrete Bishop layer in the Bay Area. Their red dots illustrate transport. The thick marker at Fort Funston is Rockland (Fig. 29). The archive rounds the 1991 symbol to tenths of a degree.
* **Reds Meadow (I5).** [PP 1293](https://doi.org/10.3133/pp1293), Table 4, no. 14, locates J-328 at 37°37′35″ N, 119°03′20″ W. The account on p. 22 describes fall beneath flow. Neither the tuff thickness nor pumice clast size supplies the width. No. 13, B-93 (37°32′47″ N, 118°35′26″ W), is within about 0.2 km of WH25 on the gorge wall. Keep it as a sampling reference without another thickness.
* **Central Valley (I10 and P5-23).** From north to south, compare Friant (49, already 9 cm in Friant-6A), 10, 19 and 11. The geography and order support this sequence, but individual holes remain uncertain. The 70W4 record gives 165 m depth and questions even the county. Show a rounded search location for the likely mark north of Alpaugh. For I19, PP 1293 Table 4 no. 2 gives 35°52′30″ N, 119°23′15″ W. This differs by 6.5 km from the parcel. Keep the common NW¼ NE¼ sec. 16, T23S R24E description and borehole 23-24-16B once.
* **Wasco attribution.** Fig. 1 of the Bulletin shows 11 as an open circle and Table 1 places H-35 about 16 km NW of Wasco. PP 1293, pp. 19–21, gives P5-23 (no. 53, Pond quadrangle, 35°40′ N, 119°20′ W) and reassigns the approximately 84 m sample to Lava Creek B on glass chemistry, morphology and colour. The printed position falls north of Wasco and the range reads 25W. The 2021 synthesis (p. 431, SN 28–29) places Bishop below the clay at 85 m and Lava Creek B above it at 72 m. Retain one disputed report at the published P5-23 position. Seek the original [Davis et al. (1977)](https://doi.org/10.1016/0033-5894(77)90029-1) core and sample key to test the two horizons and collar identity. Only the abstract was accessible. All three numbers are depths. The [2021 supplementary tables](western-basins.md#wasco-and-the-2021-glass-analyses) identify P5-23 as Lava Creek B and give a conflicting position.
* **Warner Basin (I18).** Table 1 cites Merriam & Bischoff locality 5. The BLM layer 2 township query (FRSTDIVID LIKE 'CA270100S0030E0%', outFields FRSTDIVID, remaining parameters as above) returned no section 20. The nominal column of section 5 (near 116.69° W) and row of 23–24 (near 33.29° N) locate the general area. Use 33.3° N, 116.7° W only as a township proxy. Southern California symbols overlap.
* **Wendover (I44).** N-46 is Eardley's hole about 11 km east of Wendover. [Oviatt (2023), Table 2](https://doi.org/10.31711/ugap.v51i.133) places the 1960 Wendover core in SE¼ sec. 15, T1S R18W at 40.74° N, 113.87° W, consistent with the dot and offset. It is the likely hole, pending a sample key. The register gives 99 m depth. About half of the upper 120 m was recovered. Neither the 30 cm Saltair nor Burmester value transfers here.

**Wyoming and Idaho.** The southern Wyoming symbol is consistent with I46, the Monolith Cement quarry on the Laramie River. Table 4 adds 74G20. [Mears (1987), p. 23, LBs 9](https://books.google.com/books?id=q9dFR8-RZkAC&q=Monolith) and [Mears (1991), p. 422](https://doi.org/10.1130/DNAG-GNA-K2.407) in indexed previews place the east end on Harmony bench. The variable lens in terrace alluvium can lose or concentrate ash. Its 30 cm maximum cannot bound original fallout. The northern Idaho symbol matches 26, Ash Hill at Gay Mines (78W17). The existing 50 cm conditional ceiling includes impure silt. The lower 10 cm sampled cannot replace it. The southern one matches 25, Red Rock Pass, where two fan exposures share a sample group. Neither a repeat 50 cm ceiling nor a width from the younger ash at Gay Mines is warranted.

**Registration.** Run [figure12d.py](figure12d.py) with NumPy and pyproj, optionally passing a local copy of the hashed 24-page chapter and an output PNG path for the PyMuPDF overlay. On leaf 19 at four pixels per point the crop starts at (290, 143) pt. Count right and down from its upper left, first pixel centre (0.5, 0.5). The scan lacks a stated projection. The script fits an affine transformation to 24 graticule crosses in approximate US Albers coordinates (WGS84, km). The rows of the matrix for [x, y, 1] are (4.072068, 0.025112), (0.009370, −4.102944), (−3562.9304, 2803.0795). Grid RMS is 16.9 km, maximum 36.3 km near the NW margin. Thirteen independent state boundary checks give 8.6 km RMS and 16.2 km maximum at the NE Utah corner. Sappa and DSDP 470 fall beyond the controls. At (395, 624) the inversion gives 37.69° N, 122.52° W. Checked the overlay against the printed centres. One pixel is about 4 km and one dot about 40–50 km wide. The 1991 positions alone cannot identify a borehole or separate nearby sections.

## What changes the fit

The [published case](../../../eruptions/bishop-tuff/README.md) uses the same vent and methods as the 41-section edition at b11756d1a. **The single-field estimate is 290.4 km³.** The joint result is extremely sensitive to the number of nearby holes. Its named layers sum to 163.4 km³. Eight positive excesses now support a separate 367.1 km³ unassigned component. Five come from just two drill sites. The others are I38, I45 and Ash Wash. No new eruptive phase is established by that component. The volume beyond the terminal join is 38.3% for Single, 67.8% for Joint and 93.0% for the named subtotal.

These are controlled input changes in the same section reconstruction. Each row starts from the 51 sections unless stated. Read the phase table with read_phases, modify or remove all rows of the indicated SectionIDs, then use joint_sps.evidence.reconstruct with the primary settings for bishop-tuff. Volumes are bulk km³. A dash means the unassigned component lost spatial support.

| Change | Positive residuals | Single | Joint | Unassigned |
|---|---:|---:|---:|---:|
| Earlier 41 sections | 4 | 278.31 | 146.71 | — |
| All 51 | 8 | 290.37 | 530.51 | 367.12 |
| Keep only 1012A and 1013B offshore | 5 | 287.17 | 156.91 | — |
| Keep only 1012B and 1013C offshore | 5 | 296.28 | 156.91 | — |
| Keep only 1012C and 1013B offshore | 5 | 311.12 | 156.91 | — |
| Omit only 1013C | 7 | 319.25 | 156.91 | — |
| Use the three new marine maxima as ceilings | 5 | 324.91 | 156.91 | — |
| Omit Ash Wash | 7 | 296.73 | 156.91 | — |
| Treat Ash Wash as ≥35 cm | 7 | 307.76 | 156.91 | — |
| Move Ash Wash to ST-RT-3 | 8 | 290.36 | 530.49 | 367.09 |
| Omit SW-1 and both Tecopa profiles | 8 | 362.32 | 519.57 | 341.91 |
| Omit 1BT | 8 | 309.32 | 531.60 | 364.21 |
| Omit 2BT | 8 | 303.40 | 531.40 | 365.14 |
| Remove all three new gorge minima | 8 | 289.37 | 523.56 | 380.59 |
| Remove GB and B | 8 | 288.97 | 519.01 | 375.88 |
| Use 75 cm at GB | 8 | 290.46 | 530.03 | 366.61 |
| Use 125 cm at GB | 8 | 290.29 | 530.94 | 367.55 |
| Use NAD27 at GB | 8 | 290.37 | 530.50 | 367.10 |
| Omit Pico-15 | 8 | 320.10 | 537.13 | 373.69 |
| Allow 20 cm at Pico-15 | 8 | 304.77 | 536.35 | 372.91 |
| Treat Pico-15 as measured | 9 | 301.60 | 556.09 | 392.08 |

**Prediction checks.** Published measured-section mean absolute log errors for Single fell from 3.160 to 2.638 in spatial blocks and 2.715 to 2.390 in the outer quarter. The eligible sample grew from five to six. For a paired comparison, keep the new fold masks fixed, apply them to the earlier table by SectionID, train on each complement and compare only unchanged held-out observations. On five common measurements, Single changes from 3.127 to 2.954 and 3.445 to 2.429, Joint from 4.034 to 3.924 and 3.476 to 3.213. The common block minimum error for Single improves from .285 to .200 but I40's range error worsens from 1.316 to 1.734. The three outer ranges have errors averaging 1.681 for Single and 5.215 for Joint. Stronger tests need geographically separate distal measurements, especially south of Long Valley. The extra holes alone do not validate the tail.

## Utah core and locality reconciliation

[Nash & Smith (1977), Tables 2 and 4](https://ugspub.nr.utah.gov/publications/utah_geology/utgeol4-1/utgeol4-1.pdf#page=44) link chemical analyses to the following specimens. The register keeps a single position per hole. The numbers in metres locate samples downcore.

* **BUR-43.** Bishop sample 19 at 96 m is about 9 m below Pearlette O sample 13 at 87 m. The BUR labels 313.4–317.2 ft (95.52–96.68 m) support the deeper identification. This resolves the presence of Bishop ash. Neither the label span nor the 0.3 m entry at 86 m establishes thickness at 96 m.
* **I44.** Samples 21 and 24 give 92 m at Wendover. [Clark et al. (2020), Tables 1–2](https://doi.org/10.34191/OFR-731) list WC at 323 ft (98.5 m), consistent with the 99 m account. Retain the discrepancy. [Bright et al. (2022), p. 1, Table 1](https://doi.org/10.34191/OFR-741) identify Eardley’s 1960 core and give NAD83 zone 12N 257501 E, 4513544 N and the published WGS84 pair. The coordinates represent the centre of the SE quarter of section 15, T1S R18W. Several hundred metres of uncertainty remain. A dried, broken core and no detailed log leave the contact pair open.
* **I37.** Sample 18 identifies alluvium at Little Valley, Promontory Point, also the locality of sample 12. This supplies a second name for the mapped site. Samples 20 and 23 at Saltair, 22 at S-28, 25 at Onion Creek and 26 at Payson Canyon also repeat known localities. Keep the independent Saltair width evidence. The Knolls entries in Clark et al. identify other ashes.
