# Laacher See source material

Felix Riede’s 2024 release of LSTbase contains 643 locality entries. The native workbook gives the reported thickness in centimetres in column G, the emplacement assessment in O, the mode in P, profile details in F and observer references in U–AB. The compiler describes the positions as WGS84 with variable precision. The workbook is distributed under CC BY 4.0. [Zenodo release and licence](https://doi.org/10.5281/zenodo.13732535) · [Original workbook](LSTbase.xlsx) · [Earlier catalogue and methods](https://doi.org/10.1016/j.quaint.2011.06.029)

The field review links individual spreadsheet rows to independent core descriptions, original contacts or explicit limits. It also identifies unresolved multi-profile readings, reworked material and repeated positions. The source workbook preserves every original reference and literal. [Field review](field-review.csv) · [Principal audit](../../audits/Laacher-See/README.md)

The [second field review](../../audits/Laacher-See/second-review/README.md) supersedes the original selection and preserves the earlier source files.

The [lake and borehole review](../../audits/Laacher-See/second-review/cores.md) revisits sections in the earlier selection and adds new profiles from ELSA, Switzerland and northeast Germany. The [source list](../../audits/Laacher-See/second-review/field-sources.csv) identifies each edition used for the calculations. The published logs and source images remain with their hosts.

The [Swiss and Brandenburg review](../../audits/Laacher-See/second-review/lotter.md) resolves individual AE and RL cores, a Schwanengrabenrinne layer and the Tegeler See occurrence. Use the [profile decisions](../../audits/Laacher-See/second-review/lotter.csv) over the earlier locality rows.

## Lake positions and deposit types

2 January 2027 UTC · [Position changes](../../audits/Laacher-See/second-review/positions.csv) · [Current field register](../../inputs/laacher-see-phases.csv) · [Checksums](../../audits/Laacher-See/second-review/buchholz-provenance.json) · [Previous field and fit edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f8277d81a48d2cd480dce751d9620314485231c/eruptions/laacher-see)

Four stations move and five other logs change from partial to complete. Keep the 183 survey records, 191 disjoint readings at 188 sections and every printed thickness and bound. The register now contains 78 complete and 110 partial sections. Apply [the four updates](../../audits/Laacher-See/second-review/positions.csv) by EvidenceID after the [Greifswald decisions](../../audits/Laacher-See/second-review/greifswald.csv). The position ledger retains the old coordinates. Use the same location for each survey and phase row.

### Three lakes in the Strahl register

[Strahl (2005)](https://doi.org/10.23689/fidgeo-11842), Fig. 1 and its key, and the citation of the unpublished 2004 LBGR report on p. 111, identify the lakes and drill codes. Match these to F, G and L in LSTbase. The inherited coordinates are outside the respective lakes. Use the federal gazetteer's standing-water feature as a proxy. Convert RECHTS and HOCH from EPSG:25832 to EPSG:4326 with longitude first. The figures below are WGS84 displacements from the previous sites. All three stations retain kilometre-scale uncertainty.

| Site and core | Figure key | GN250 suffix after DEBKGGND0000 | East, north (m) | Move (km) | Check |
|---|---:|---|---|---:|---|
| LST-155 Breitlingsee BRE D | 24 | 1RJX | 736453.031, 5809139.556 | 4.714 | Keep 2.5 cm at 1948.5–1951 cm. FRIEDE_35 and occurrence 154 locate the lake. FRIEDE_374 repeats the eastern point. |
| LST-220 Stolpsee STO C | 1 | 21H4 | 781267.239, 5899952.212 | 42.367 | FRIEDE_88 within 148 m. Fig. 6, p. 99, places the marker near the reported 21.46 m and marks reworking above. Keep the reported >1 cm minimum only, conditional on retention of the original seam. |
| LST-231 Wittwesee WIT E | 44 | 1UMS | 763575.442, 5893398.662 | 25.973 | FRIEDE_99 within 230 m and GK 2843 consistent. The reported bed spans 1552–1553.5 cm. |

[RESET specimen crosswalk](../../audits/Laacher-See/second-review/reset.csv) · [BKG GN250](https://gdz.bkg.bund.de/index.php/default/geographische-namen-1-250-000-gn250.html) · © BKG (2026), [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0), [sources](https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_gn250.pdf). Coordinates transformed by the catalogue. Independent footprint checks via Photon used [Breitlingsee](https://www.openstreetmap.org/relation/1502071), [Stolpsee](https://www.openstreetmap.org/relation/3640083) and [Wittwesee](https://www.openstreetmap.org/way/14351167), © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

The [Brandenburg borehole service](https://geo.brandenburg.de/server/rest/services/LBGR/Bohrpunktkarte_Brandenburg_26/MapServer), layers 8 and 3, returned no matching named hole across those lake extents. Hy RhM 57/73 is 16 m deep but lacks the WIT E identifier. Reopen for the original drill book. [Juschus et al. (2025)](https://doi.org/10.23689/fidgeo-10832), Fig. 11, label **BRE C** at about 19.5 m. Neither this plot nor the similarly deep Netzen packet (LST-196) establishes a second independent BRE D width. Keep BRE C as an occurrence only. Retain the 0.5 cm Kb Fas 2/2024 bed separately. The Stolpsee redeposition warning in Strahl pp. 105–106 also applies to TLP 10 (198). Test omission of both disturbed seams.

### Sacrower See and Rehwiese

The 2026 release for **SAC05/15** identifies the 10 November 2005 piston core at 13.097° E, 52.440° N in all three event headers, [biogenic silica](https://doi.org/10.1594/PANGAEA.992688), [CNS and isotope measurements](https://doi.org/10.1594/PANGAEA.992691) and [XRF and susceptibility](https://doi.org/10.1594/PANGAEA.992704). Use this fix for LST-208, 554 m from the former point, with about 0.1 km nominal precision. Treat the geographic pair as WGS84. The event header gives no explicit datum. Retain 3 cm at 1173–1176 cm from Riede. The [archive](https://doi.org/10.1594/PANGAEA.992718) uses LST as a chronological tie. Chemical sample spacings and the 17 m penetration do not measure the bed. The full [Enters et al. article](https://doi.org/10.1007/s10933-009-9362-3) was unavailable beyond its abstract.

For **RW09** (LST-205) the [profile chronology](https://doi.org/10.1594/PANGAEA.772957) and [microfacies](https://doi.org/10.1594/PANGAEA.772958) share a generic palaeolake position at 13.182833° E, 52.413880° N. The compiler location matches Rehwiese in Berlin-Nikolassee. FRIEDE_230 is 41 km away. Await a field plan tying the individual A/B and C/D pairs to coordinates and the 2 cm layer. Keep the existing single record. Annual layer widths around the marker supply no new measurement.

### Local recovery

The following five descriptions in [Greifswalder Geographische Arbeiten 26](https://doi.org/10.23689/fidgeo-1958) report one LST layer in the host sequence. None describes sampling just a particular member. Infer complete local recovery from the surrounding strata and the absence of reported disruption at that bed. Keep LLST tentative in each case. These are preservation judgments, separate from the correlation and subject to lake focusing.

| Section | Direct evidence |
|---|---|
| LST-153 | Kleinmann, Merkt & Müller, pp. 59–61. BLA00 spans the 2 cm bed at 13.23 m in Allerød calcareous mud. The pollen description covers only part of the Allerød. |
| LST-218 | Same authors, p. 61 §3.2. SI1 has 2.5 cm at 24.50 m in a laminated sequence, 200 varves below the Younger Dryas. Slippage is reported near the base. |
| LST-229 | Börner, p. 16. About 10 mm of ash within 15 cm basal peat in BK 5E. Wood just below gave 11,640 ± 305 radiocarbon yr BP. The separate BK 4E profile remains independent. |
| LST-446 | Schulzensee log, p. 119 §3. The 16.5 m profile contains a roughly 1 cm tuff at 1403 cm within the carbonate and algal mud succession. |
| LST-460 | Homann, Merkt & Müller, pp. 35–36. The redeposited 5 cm chalk precedes the Allerød mud containing 2 cm LST. Younger Dryas mud follows. |

Keep 175 and 444 partial because the authors describe bioturbation and lateral disturbance respectively. Compare the five promoted sections with their prior lower-bound treatment. The 11 reported minima remain partial.

### Bed evidence across the register

[Urbanski (2003)](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/dissertation_derivate_00001227/d1227.pdf), pp. 44–48, 63–64, 71, Fig. 4.2 and Appendix A-2-1, permits three positive classifications in the Nickenich pit. Use the [existing package arithmetic](../../audits/Laacher-See/second-review/README.md#nu01--nickenich-pit).

* **NU01-L and NU01-C** are `main_fall`. The author logs the first sequence through the double slate bed as primary column fallout and identifies VI–X and C3 as the main pumice fall. The 14 cm transition is also lapilli fallout, with its C3 boundary conditional. Flow I is excluded. Fines in X alone cannot establish a second contribution.
* **NU01-B** is `combined`. Besides the OBB pumice beds, the thickness includes the upper B lapilli sequence. On p. 71 the author explicitly identifies co-ignimbrite ash **within those lapilli beds at this pit**. Exclude the HBB-III ignimbrite and OBB-A/C flows as before. No independent ash thickness follows.
* **NU01-A** remains `unknown`. HBB-IV is an unsampled interbedded ash and pumice package. The 144 cm ceiling cannot isolate the origin of every retained part.

The other 187 readings also remain `unknown`. To reproduce the grouping, check all 156 numeric LST identifiers against their original workbook row, especially F, G, I, O, P and T, then apply the linked case overrides. All 156 say Fall in P. Primary emplacement, even where secure, cannot distinguish column material from accompanying fallout. The ten unassigned proximal packages retain their original scope. At Wingertsberg the soil and heavy-mineral comparison in [Semmel & Petschick (2006), Table 2](https://doi.org/10.23689/fidgeo-12217) does not partition the compiler's 500 cm. Its printed grid also covers Wassenach. Do not transplant that point. [Hahn & Opp (2011), Table 1](https://www.hlnug.de/fileadmin/shop/publikationen/geologie/geologisches_jahrbuch/Geologisches%20Jahrbuch%20Hessen%202011%20Band%20137.pdf#page=69) distinguish primary horizons below relocated soil at 254, 275 and 314. The fine layers between pumice beds lack process-specific assignments.

For the 31 non-numeric identifiers outside NU01, use the event-specific references and these groups.

* Ten [ELSA rows](../../audits/Laacher-See/second-review/eifel.csv), MUR2, GLOWE3 and FAS2 measure marker beds or their envelopes. The Glowe correlation is tentative. PLAN18-L1B bounds a host interval.
* Four [Rösch profiles](../../audits/Laacher-See/second-review/roesch.csv), AE3, RL300, RL305, BK4E and seven other [pollen logs](../../audits/Laacher-See/second-review/pollen-contacts.csv) resolve ash thickness without a source mechanism.
* MFM84 and MFM09 are separate [Meerfelder records](../../audits/Laacher-See/second-review/buchholz.md). [Zolitschka (1988), p. 90](https://doi.org/10.23689/fidgeo-1031) separates a possible additional fine fall above the two-part 4 cm ash bed from later erosion. Keep the minimum.

The register retains 32 certain, 87 ambiguous and 72 unresolved phase assignments. No recovered analysis identified a new member at a specific unresolved bed.

### Other occurrences and search limits

Searches covered Laacher See, Laacher Bimstuff, Mächtigkeit, Bohrung, the named German profiles, Rehwiese, Sacrower See, Vallensgård Mose and Seckbruch via DataCite, Crossref, GEO-LEO, PANGAEA, the borehole register and a paper library. OpenAlex rate-limited queries. Cross-check with the [locality ledger](../../audits/Laacher-See/second-review/localities.csv).

* The Greifswald volume confirms Diebelsee (160), Herthamoor (395, 1179–1180 cm) and Bolzsee (373, 13.7 m depth). Kreutzsee 186, Zieskensee 467 and Stechlinsee II lack an isolated measured bed. In [Plauer Stadtwald](../../audits/Laacher-See/second-review/cores.md), the 5 mm seams corroborate 436. B 27/1 contains reworked ash. Niedersee at 1.16 m and Hennigsdorf Hy HgdB 23/2011 UP remain occurrence evidence only.
* [Reinig et al. (2021), Methods and Extended Data Fig. 2](https://doi.org/10.1038/s41586-021-03608-x) describe wood in or associated with MLST ignimbrites and Britz layers at Brohl, Tönisstein, Kruft, Meurin and Miesenheim. Keep these separate from the airborne records 509, 533 and 538. [Warken et al. (2025)](https://doi.org/10.1126/sciadv.adt4057) add a chemical time marker at Herbstlabyrinth HLK2 (compare 276). Neither this marker nor the Greenland sulfate candidates give a local ash width. At [Rachelsee](https://doi.org/10.7892/boris.128444) the middle-stage correlation concerns particles (142).
* The [Bornholm report](https://doi.org/10.22008/gpub/38262) landed on a catalogue page without the readable profile. Keep the 1 mm at 018. Seck-Bruch (491) conflicts with FRIEDE_271 by about 30 km. Await the Dietz et al. (1958) location before moving it. Further changes need original drill coordinates or bed contacts. No new independent thickness emerged.
