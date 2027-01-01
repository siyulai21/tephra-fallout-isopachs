# June 1912 · Novarupta source record

[Field decisions](../../audits/novarupta-1912/README.md) · [Log reading cards](../../audits/novarupta-1912/PLATE.md) · [Localities](../../audits/novarupta-1912/localities.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#novarupta-1912)

[Additional occurrences](occurrences.csv) · 1 January 2027. The [North Pacific audit](../../audits/novarupta-1912/NORTH-PACIFIC.md) explains all 503 additions, the Vancouver reports and the approximate map positions. The replay appends these reports to the original 14 archive records. They do not change the survey, phase table or fitting inputs.

[Martin’s seven field readings](../../audits/novarupta-1912/martin.csv) separately extend the phase register at Douglas village, Takli Island and five Kodiak archipelago sites. See the [source checks](../../audits/novarupta-1912/NORTH-PACIFIC.md#martins-1912-field-observations).

Search and reconciliation on 18 December 2026. These are reduced site facts and our interpretations. Blank cells mean the field was unavailable or inapplicable. Longitude is negative west except in the explicit **west** degree-minute or degree-minute-second strings. One inch is 2.54 cm and one foot 30.48 cm. [Source and accepted file hashes](../../audits/novarupta-1912/provenance.json) identify this edition.

## Sections

* [Hildreth and Fierstein 2012, USGS PP1791](https://doi.org/10.3133/pp1791), pp. 45–51, 54–55, 65, 68–77, 87–88, 141–142 and 158. [Logs](logs.csv) and [contacts](contacts.csv) retain all nine profiles on p. 50. Phase 0 keeps intervening material or ambiguous intervals out of the sum. Phases 1, 2 and 3 group A+B, C+D+E and F+G+H. See [unmarked figure 20](figure-20.png) and the [page, scale, edition and paths](../../audits/novarupta-1912/PLATE.md). The book states its public-domain status on the copyright page, except for third-party material. Figure 20 is the USGS authors’ section drawing with no outside rights credit. Only that figure and our annotated variants are reproduced here.
* [Fierstein and Hildreth 1992](https://doi.org/10.1007/BF00430778), pp. 646–650, 654–657, 663 and 677–681. Compare Tables 5 and 7 and PP1791 p. 87 on the fraction outside the 1 cm level. [Selected station fields](stations.csv) have one representative sample ID per section and layer entry. See the [publicly indexed text](https://www.academia.edu/32911729/The_plinian_eruptions_of_1912_at_Novarupta_Katmai_National_Park_Alaska), “Glass shard proportions” and [NPS catalogue](https://irma.nps.gov/DataStore/Reference/Profile/94005). Table 3a identifies distance in km, bearing from the dome, fallout section number, total thickness in cm, sample and colour zone. Its E and H blocks select specific horizons. We omit the geochemistry. The [archived article](https://zenodo.org/records/1232468) scan, 39 pages, SHA-256 `0e38b4d542cab2ea60c6a26b1cf70019fd645a179ca79df95f7e504aa894cd67`, confirms the transcription. Use printed pp. 655–656 (PDF 10–11). See the [station check](../../audits/novarupta-1912/README.md#the-printed-stations) for sample positions and possible exceptions to cumulative coverage. On 19 December 2026 we rechecked printed pp. 654, 656 and 657 against the archived scan. Table 2 keeps two Katmai River sections separate. Table 4 puts K-285, K-732 and K-803 at 19, 2.3 and 17 km, respectively, versus 15, 3 and 18 km in Table 3a. Retain Table 3a as the joint source of working range, bearing, section and layer thickness. Table 4's percentages describe componentry. Search the [1989 thesis](https://dggs.alaska.gov/pubs/id/27791) and logs by K-854, K-913, K-889 and section number.
* [Alaska Volcano Observatory](https://avo.alaska.edu/volcano/Novarupta) supplies the dome reference. We used the station and sample archives of Alaska Division of Geological & Geophysical Surveys (DGGS) and AVO. [Worden, Schaefer and Mulliken 2018, MP165](https://doi.org/10.14509/30059), `tables/mp165.xls`, sheet mp165, rows 277–305, citation 125. Workbook SHA-256 `499b1ae2ce50ef690da6f86eb318806d4464dc66fbbe6f37532b87adfc331d24`. The last nine station coordinates in this group are approximate alternatives for the logs. We matched the number and name, separate from the plotted Figure 12 series. K-16 marks the dome. The Curtis and Houghton entries index other exposures.
* [Mulliken, Schaefer and Cameron 2018, MP164](https://doi.org/10.14509/29847) [distribution archive](https://dggs.alaska.gov/webpubs/data/mp164_tephra-distribution-database.zip) SHA-256 `b5bc630c19c20a4cb91add9e214f39d0f5f9384759b3976eda11f2dab4c8bca4`. Reviewed 202 Novarupta 1912 CFE sample records across 104 station IDs. Check the lithology before using dimensions. K-192A to C together cover 19 cm. [Federman station 5967931](https://avo.alaska.edu/geochem/station/5967931) supplies one 37 cm bed across splits, including [161641](https://avo.alaska.edu/geochem/sample/161641), [161671](https://avo.alaska.edu/geochem/sample/161671) and [161721](https://avo.alaska.edu/geochem/sample/161721). The [paper](https://doi.org/10.1016/0377-0273(84)90024-6) and [thesis](https://avo.alaska.edu/explore/reference/23) overlap.
* [Cameron, Crass and AVO staff, 2022, GeoDIVA DDS20](https://doi.org/10.14509/30901). We selected fields, grouped samples, supplied alternative positions or estimated coordinates, converted units, derived layer sums and assessed association. These are our changes and interpretations. No state endorsement. See use constraints for [MP164](https://dggs.alaska.gov/metadata/MP164.faq.html), [MP165](https://dggs.alaska.gov/metadata/MP165.faq.html) and [DDS20](https://dggs.alaska.gov/webpubs/metadata/DDS20.faq.html).

## Additional field checks on 23 December 2026

[Houghton et al. 2004](https://doi.org/10.1007/s00445-003-0297-7), Figs. 6–12 and 18. [Proximal readings](proximal.csv) transcribe six individual thickness facts from the authors’ photo captions in metres. The `position` column identifies the polar log or the approximate sector used with the caption distance. See the [phase register notes](../../audits/novarupta-1912/LAYERS.md#near-vent-measurements) for local units and MP165 conflicts. The [phase replay](../../../benchmarks/novarupta.py) also reads the field and station sheets and Fig. 20 contacts. PP24 E comes directly from the PP1791 Fig. 24 caption. No third-party photographs, articles, or digitized map labels accompany the six facts.

The [partial sections](partial.csv) follow PP1791 Figs. 15 and 67 and pp. 158 and 165. Slashes match successive layers to quantities within one section. A leading `>` codes the interpreted minimum at an eroded top and `~` preserves an approximate value. [Position checks](../../audits/novarupta-1912/LAYERS.md#partial-sections-in-pp1791) use the Alaska GNIS archive linked below, primary coordinates for Knife Creek and source coordinates for Katmai Canyon.

The [follow-up](../../audits/novarupta-1912/README.md#follow-up-on-23-december-2026-utc) used the same PP1791 PDF, MP164 distribution and MP165 workbook identified above. SHA-256 for the additional records inspected locally follows.

| Record | SHA-256 |
|---|---|
| GNIS DomesticNames_AK_Text.zip | `f955feecacd4e62edb1b86f55cf490daba3c70c4433b191e5136f567483322ff` |
| Sharma 1986, MMS 86-0018 | `03bee4e52460949b14902b8f6efc526435e27449b4822c9393c754a17b577f35` |
| DSDP Leg 18, Site 179 | `0cf275b4b69d1f774fb5955e103b5b1b99dc923b23f4e86524044c2949832287` |
| Payne and Blackford, Kenai proof | `2e4be140b0552c151a7c0124d7708f4873dfced5c3d5c09528ef91e3ff1209cc` |

## Soils and early reports

[Field sheet](field.csv) gives original units, terms added at a single exposure and the positioning choice. For the [soil records](soils.csv), open the USDA NRCS Official Series Description by first letter and series, for example [AFOGNAK](https://soilseries.sc.egov.usda.gov/OSD_Docs/A/AFOGNAK.html), [SHARATIN](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SHARATIN.html) and [NARROW_CAPE](https://soilseries.sc.egov.usda.gov/OSD_Docs/N/NARROW_CAPE.html). Keep underscores. Compare the HTML digest, revision, Typical Pedon, Type Location, Remarks and Additional Data. We use only horizons explicitly linked to 1912. Compare [KIZHUYAK](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KIZHUYAK.html) with [KALSIN](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KALSIN.html).

* [Rieger and Wunderlich 1960](https://upload.wikimedia.org/wikipedia/commons/9/97/Soil_survey_and_vegetation_-_northeastern_Kodiak_Island_area%2C_Alaska_%28IA_soilsurveyvegeta00rieg%29.pdf), pp. 12–15, 22–23 and 27–31. Kalsin position follows the [2024 Census road line](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_02150_roads.zip) 1107052057297 for 1.9 miles south from the junction with 11010936310235 (57.581481, −152.453091), along successive chords. Modern alignment is a proxy.
* [Detterman and Reed 1973, USGS B1368-A](https://doi.org/10.3133/b1368A), pp. A14, A43, A47 and A49, [DGGS copy](https://dggs.alaska.gov/webpubs/usgs/b/text/b1368a.pdf) PDF pages 21, 50, 54 and 56. SHA-256 `e45c0be69080e4587528e5a77b5df0c674f0a2dedb063bde38aa0d3e5f1c3173`. Use [Table 1](https://dggs.alaska.gov/webpubs/usgs/b/text/b1368a.pdf#page=60) and [Sullivan et al. 1970](https://doi.org/10.1017/S0033822200036365), pp. 330, 332, to place C-6 and C-7 by dated horizons W-2123 and W-2148. Pedro Bay shown at locality scale only. DR14 is 4 miles NE of the [north side of the bay mouth](https://www.adfg.alaska.gov/FedAidPDFs/RIR.2A.1998.25.pdf), Table 8, 2-F-H-010-97. DR43 is 0.5 mile NE of GNIS 1407973. Assume 45° and mean Earth radius 6371.0088 km for those two offsets.
* [Martin 1913, National Geographic 24](https://archive.org/details/sim_national-geographic_the-national-geographic-magazine_1913-02_24_2), pp. 157–158, 166, 172, 176. [Smith 1917 USGS B655](https://dggs.alaska.gov/webpubs/usgs/b/text/b0655.pdf#page=100) p. 100. [Schaaf 2004, Witness](https://npshistory.com/publications/katm/witness.pdf#page=14), pp. 15–16, note 17, quoting Thompson. See also [NPS historical account](https://npshistory.com/publications/katm/hrs/chap3.htm). Kaflia uses the locality in [Payne and Symeonakis](https://doi.org/10.1007/s00445-012-0674-1), Historical Tephra, row 43. Compare named places to [USGS Alaska GNIS](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_AK_Text.zip) by ID. Brooks Camp uses [NPS site 006](https://irma.nps.gov/DataStore/FileSource/Get/2271979?filename=Katmai+National+Park+and+Preserve+-+Acoustic+Inventory+Report_508.pdf#page=131).

## Cores

* [Shelikof](shelikof.csv) preserves the 25 L480WG and D181EG ash intervals including the matched D181WG metadata. [NOAA NCEI IMLGS regional query](https://www.ncei.noaa.gov/erddap/tabledap/IMLGS_Marine_Geology.csv?&latitude%3E=53&latitude%3C=60&longitude%3E=-158&longitude%3C=-143&BEGIN_DATE%3C=1982-12-31T00:00:00Z), 3,789 interval rows, SHA-256 `ff7ad53fb4127d240115400939a73d872c144c6fc03c3d0dd9910d0bad8dbe28`. [USGS archive](https://doi.org/10.7289/V55T3HGJ). Join IMLGS and interval number, check `TEXT1=ash`, `mixed` indicates additional sediment in TEXT2. Compare primary and duplicate voyage coordinates, date, sample and water depth. Use Appendix A header positions (`north`, `west`) in [Hampton 1983, USGS OFR 83-200](https://dggs.alaska.gov/webpubs/usgs/of/text/of83-0200.pdf), SHA-256 `60546f9f02ce1a2e9bf6faee8c4a9340d3aaa578ba10a342d6aa5ac2b9e44749`. PDF page numbers include cover. Compare pp. 8–9 and Figures 2B and 9.
* [Gulf of Alaska](gulf.csv). Of 37 sample records linked to [AVO reference 523](https://avo.alaska.edu/explore/reference/523), eight give Katmai depths. Append each sample ID to `https://avo.alaska.edu/geochem/sample/`. [Nayudu 1964](https://doi.org/10.1016/0025-3227%2864%2990058-1) original log table still needed. Use the same cruise and station with [Nayudu and Enbysk 1964](https://hdl.handle.net/1773/16053) Table I p. 316 for positions when available, and p. 324 for BB20. Retain AVO NAD83 approximations alongside the degree-minute values. Assumed unknown datum difference is small relative to marine positioning uncertainty.

## Relief

[Archived observation maps](https://github.com/siyulai21/tephra-fallout-isopachs/blob/dfd1db5271eca007f5bf4c69d0db9fa3dea5e675/eruptions/novarupta-1912/observations/README.md) only. [Source URLs, hashes and windows](terrain.json) · [Derived display grids](relief.npz) · [Rebuild](../../../benchmarks/novarupta_terrain.py). Set negative elevations to zero and round to metres. Use GSHHG for coastlines and lakes. No site moves or model changes. [NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74), CC0 1.0, 15″ cell centres on regional views. Copernicus GLO-90 posts for close views, 1200 per degree of latitude and 800 per degree of longitude here, 600 north of 60° N. The default relief fills outside the crops. Put the 13 original GeoTIFFs in one folder. Run `python -m benchmarks.novarupta_terrain FOLDER` with GDAL and NumPy to verify the arrays and identities. Use `--write` only when creating absent files.

Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90. Subsequent redistribution of the derived arrays and imagery is subject to article 6 of the [GLO-90 licence](../../../src/empirical_isopach/assets/relief/README.md).

Other than the public-domain plate and derived terrain, this release contains our own numerical reductions, interpretation and outputs. No publication PDFs, publisher figures, access credentials, service responses or institutional copies are included.

## Island locations and photo scales

[Decisions, map and enlarged logs](../../audits/novarupta-1912/LAYERS.md#kodiak-and-shuyak) · [Island readings](island-sections.csv) · [Selected local beds](partial.csv)

The soil descriptions and marsh study identify individual profiles but do not tabulate their coordinates. Use the original USGS Historical Topographic Map Collection GeoPDFs below (public domain, 1:63,360). Read pixel/line coordinates at GDAL's 150 dpi rendering, upper left origin, and transform each point with `gdaltransform -t_srs EPSG:4326 sheet.pdf`. Preserve the transformed digits for replay only. The [numbered key](../../audits/novarupta-1912/stations.jpg) adds approximate locations to clipped USGS maps. It contains no satellite imagery.

| IDs | Original | Pixel x, y | Geographic check |
|---|---|---|---|
| 1–4 | [Afognak C-2 and C-3, 1952](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/AK/63360/AK_Afognak%20C-2%20and%20C-3_353918_1952_63360_geo.pdf) | 1445.99, 1954.95 · 1533.30, 2097.73 · 1500.30, 2036.85 · 1449.38, 2219.76 | Two Skiff Passage arms, Bear Trail clearing and the clearing NW of the former lake at South Carry |
| 5 | [Kodiak D-2, 1949](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/AK/63360/AK_Kodiak%20D-2_356829_1949_63360_geo.pdf) | 933, 2393 | South-facing ground north of upper Buskin Lake, above the valley floor |
| 6 | [Kodiak C-2, 1949](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/AK/63360/AK_Kodiak%20C-2_356804_1949_63360_geo.pdf) | 1197, 1235 | Level floor inland of the tidal flat near Tiller, inside the road bend |

For [Shennan et al. (2018)](https://eprints.whiterose.ac.uk/137583/1/1-s2.0-S0277379118305468-main.pdf) extract the native JPEGs with `pdfimages -f 4 -l 10 -j shuyak.pdf marsh`. Fig. 3 is image 000. Use its panel B crop (845,12), 801 × 930 pixels. Regress four corresponding mile lines in each direction against the Afognak sheet crop (1070,1540), 760 × 840. Local x lines 119/300/482/664 map to 168/318/468/618, y 215/424/631/842 to 267/417.5/568.5/719. RMS residuals are 0.23 and 0.70 sheet pixels. The article stretches the two axes differently. Frame transfer, shoreline change and a schematic match to the aerial image dominate these residuals.

In the Fig. 3 detail crop (0,905), 1659 × 1428 resized to width 1150, linearly map the laboratory markers from each image rectangle to its panel B frame. Coordinates in the table are local to the corresponding crop. Use the paired core centre at F. Compare open ground with the pre-1964 shoreline as directed by the caption.

| Panel | Detail x / y extents | Dot x, y | Panel B x / y extents | Projected x, y in B |
|---|---|---|---|---|
| C | 11–516 / 14–480 | 186, 342 | 345–419 / 372–440 | 370.64, 419.86 |
| D | 524–1139 / 14–480 | 825, 339 | 449–505 / 587–631 | 476.41, 617.69 |
| E | 11–640 / 492–979 | 522, 822 | 382–449 / 492–553 | 436.43, 533.33 |
| F | 649–1138 / 492–979 | 741, 798 | 355–460 / 712–831 | 374.75, 786.77 |

For thickness use the original outcrop images 004 (1895 × 1198), 002 (1777 × 999) and 006 (1954 × 729), respectively. The first white box spans approximately y 458–682, 339–584 and 59–184. Compare the independent right-hand scales of about 8.7, 9.8 and 5.1 px/cm. See [contact picks and rights](../../audits/novarupta-1912/LAYERS.md#kodiak-and-shuyak).

For **7**, use the 1 km west offset as published. [DGGS MP165](https://doi.org/10.14509/30059), worksheet row 282, citation 125, station 6034871, places section 14 at 58.265° N, 155.175° W (approximate NAD83), about 0.93 km at 267°. For **8**, use [PP1791 Fig. 5](https://www.arlis.org/docs/vol1/D/795250655.pdf#page=24). On PDF page 24 scaled to height 4440 px, crop x 1770, y 1515, width 770, height 650. From dome (87,526) to the channel below Glacier 4 (355,302), the displacement is 268 east and 224 north against ~355 px per 5 km. Use 5 km at 50° with kilometre-scale uncertainty. Fig. 46 gives no coordinates. No contour values enter either reading.

SHA-256 of the reviewed files, retained outside Git.

| File | SHA-256 |
|---|---|
| Shennan et al., White Rose 137583 | `d69dda8ec656a73561786d56494109867f76a121d3438b2df627af6af684bfc7` |
| Kellogg and Nygard, scan exploratorystudy07kell | `d6ce3d09e1a616071f62ae81d15caf18b8bde91981a05d6afb444d69f3522c7f` |
| Afognak 353918 | `407e8eeef968848365d68a9399a9cfc1843f3e4fa0521e93bef4e4f91c0e743c` |
| Kodiak 356829 | `5d365e9d052a30831d89015ea3506cf76f21cc475ef14f7e808da35dfe5c7865` |
| Kodiak 356804 | `2905157117404787b12341b736b323bc4a83e010e0338459476e9011bb6c9a9f` |
| MP165 ZIP | `9d7dfcc4b50417ac3ac9ef6e76f2929cb8febc8e860360ed6c221885dc9b2fb5` |
