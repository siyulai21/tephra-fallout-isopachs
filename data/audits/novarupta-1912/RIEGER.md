# The 1912 bed in seven Kodiak Island soil profiles

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6fbcc53afae1814123b9690014b47303861fa506/data/inputs/novarupta-1912-rieger-reported.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6fbcc53afae1814123b9690014b47303861fa506/data/inputs/novarupta-1912-rieger-fitting.csv) · [Transcribed contacts and positions](rieger.csv) · [Phase register](../../inputs/novarupta-1912-phases.csv) · [File hashes](rieger-provenance.json)

Seven profiles extend the [Fenner edition](FENNER.md) to 98 positions with 72 measurements, 17 minima, eight ranges and one upper bound. The phase register now contains 242 readings at 125 sections. Count each of the seven profiles once. Fitting evaluates minima at the reported lower endpoints.

## Identifying the bed

Rieger and Wunderlich (1960), [*Soil Survey and Vegetation, Northeastern Kodiak Island Area, Alaska*](https://archive.org/download/soilsurveyvegeta00rieg/soilsurveyvegeta00rieg.pdf#page=6), Soil Survey Series 1956 No. 17, pp. 2 and 21, explicitly identify the surface volcanic ash across the survey area with the June 6–8, 1912 Novarupta fall. This identification also applies where the individual profile only says volcanic ash. Older ash in buried soil is excluded. The authors describe four common textural subdivisions, from gray silt at the top through yellow-brown silt and loamy fine sand to gray-brown fine sand below. They also describe losses from slopes and redeposition on alluvial plains. Use the individual profiles and their contacts. The generic thickness ranges and the historical summary for Kodiak town are excluded.

In the [printed descriptions, pp. 27–31](https://archive.org/download/soilsurveyvegeta00rieg/soilsurveyvegeta00rieg.pdf#page=31), zero depth is the base of recent organic cover. The table gives successive depths **in inches down from that boundary**. Multiply the final depth by 2.54 for centimetres. Do not add cumulative depths. C1–C4 are soil horizons, with no unique ties to the regional A–H layers or Episodes I–III. Keep one undifferentiated distal record per bed. Completeness refers to the local preserved succession. No adjustment for settling, wind, soil development or moisture is justified.

| ID and pages | Contact depths (in) | Retained cm | Evidence for the decision |
|---|---|---:|---|
| RW-KD, 27–28 | 0 / 2 / 6 / 8 / 11 | 27.94 | Kodiak silt loam, four expected horizons between an organic mat and buried A1b. Both external boundaries are abrupt and smooth. Table 7 gives the typical profile analyses. |
| RW-SA, 29 | 0 / 1½ / 4 / 7 / 10 | 25.4 | Salonie, four horizons over buried A1b at 10–10½. Stream overflow left silt in the **overlying mat**. Exclude it. Both outer contacts are abrupt and smooth. |
| RW-CH, 31 | 0 / 5 / 7 / 10 | ≥25.4 | Chiniak, three horizons over buried gravelly loam. Grains in the covering mat and no distinct gray silt cap suggest possible top loss. Retain the coherent bed as a partial minimum. |
| RW-PA, 30 | 0 / 2 / 4 / 5 / 8 | 20.32 | Pasagshak, intact four-part order between leaf mat and buried Ab at 8–10. Flooding possible. The logged locality is at Anton Larsen Bay. |
| RW-ST, 31 | 0 / 8 / 12 | 30.48 | Saltery, firm silt over loose fine sand. Abrupt smooth contacts with new peat above and old fibrous peat below. |
| RW-OL, 31 | 0 / 4 / 9 | 22.86 | Olds, gray-streaked silt over loamy fine sand. Abrupt smooth contacts under root mat and above buried peat. Exclude the sand lens within the peat. |
| RW-PY, 29 | 0 / 4 | ≥10.16 | Pyramid, a single residual sandy horizon over cobbly A1b. The authors document wash from these steep slopes. Treat as partial. |

The peat and half-bog profiles show coarser material downwards and sharply bounded fine tops. Their two-part descriptions may combine multiple original layers. Count the bounded local beds as complete, with less confidence than at RW-KD. Saturation and sediment trapping could affect the peat sites, and overbank redistribution remains possible at RW-SA and RW-PA. The minima assume no net concentration of the retained ash. Check the whole clustered group together in sensitivity runs.

## Tying names to places

[Table 4, pp. 22–23](https://archive.org/download/soilsurveyvegeta00rieg/soilsurveyvegeta00rieg.pdf#page=26), footnote 6, identifies three modal profiles. The road references and horizon matches below link those analyses to the descriptions. The other four sites use the places in the text. No station coordinates were printed.

Positions are road-corridor proxies, uncertain by kilometres. Chosen distances identify representative segments near the stated locality. For replay use the [2024 Census Kodiak Island road vectors](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_02150_roads.zip), treating NAD83 as WGS84 at this scale. Starting at the first stored vertex of the listed LINEARID, sum geodesic lengths of successive segments. Interpolate the last segment along its forward azimuth. Use [Alaska GNIS](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_AK_Text.zip) and the [1949 USGS Kodiak C-2 and D-2 sheets](../../sources/novarupta-1912/README.md#island-locations-and-photo-scales) as locality checks.

* **Anton Larsen Bay Spur Road 1107052057161** begins at −152.533521, 57.775703. Use 8 km for RW-KD in the hilly crossing. S31524–26 specify 1.3 miles north of the Naval Ski Chalet. The precise historical chalet location is unresolved. C2 at 2–6, C4 at 8–11 and buried soil at 15–23 match p. 28. Use 13 km for RW-PA on the inland approach to the bay head, south of GNIS 1398330.
* **Chiniak Highway 11010936310235** begins at −152.576262, 57.703000. Use 15 km near the lowlands at the head of Middle Bay for RW-ST. For RW-SA use 16.5 km as a proxy for the old Saltery road junction on the south side, then project 1.2 miles (1,609.344 m per mile) toward Saltery Cove, GNIS 1409034, −152.7522222, 57.4983333. This approximates the valley direction. S31527–29 match the 7–10 basal ash and 10½–19 buried CGb. Use 30.5 km for RW-OL near the head of Kalsin Bay, west of Kalsin Creek mouth 1404375. Use 37 km for RW-CH along the southern shore south of GNIS 1404374. S31510–11 match 0–5 silt and gravel below 13 inches.
* **Pasagshak Road 1107052057297** begins at −152.453091, 57.581481. RW-PY uses 10 km in the ridge corridor south of Kalsin valley. The log gives no mileage or side of road. This has the weakest position control.

The [survey terrain archive](../../sources/novarupta-1912/README.md#relief) provides an independent topographic check. In the Copernicus GLO-90 Kodiak window, use the nearest post, row = round((57.95 − latitude) × 1200), column = round((longitude + 152.75) × 800). RW-KD is on higher ground at 135 m. RW-SA, RW-PA, RW-ST and RW-OL are at 24, 23, 3 and 5 m. The RW-CH and RW-PY road markers identify only the vicinity. At RW-CH the road post is 36 m and the actual shore exposure should be lower. At RW-PY the road post is only 11 m but heights reach 317 m within six rows and nine columns of it. The ridge side remains unresolved.

## Repeats and exclusions

The previously retained KAL matches the p. 30 Kalsin depths exactly. Leave it once. Table 8 repeats disturbed Kellogg and Nygard material. Their [profile 62, p. 112](https://archive.org/details/exploratorystudy07kell/page/112/mode/1up), at Middle Bay also has 12 inches, but it rests on organic-rich loam then silty clay loam. RW-ST rests on fibrous peat through at least 30 inches. Their profile 60 above Buskin Lake has a separate tundra log. Neither is repeated here. The newer [NRCS profiles](../../sources/novarupta-1912/soils.csv) include P-PYRAMID (18 cm) near RW-CH and P-YUKUK (17 cm) near RW-PY. Their different sections, ground conditions and depths distinguish these from the older logs. Neighbouring position uncertainties overlap.

The remaining Table 4 samples S31512–23 and S31530–35 give selected engineering intervals, with unmeasured gaps. No thickness was inferred across them. Sharatin on p. 29 shows post-deposition mixing and Kizhuyak on p. 30 contains washed ash. The p. 31 Ugak description, 0–6–10 inches with peat at 10–11, matches the [NRCS Ugak log](https://soilseries.sc.egov.usda.gov/OSD_Docs/U/UGAK.html). The printed hills east of Kalsin Bay conflict with the later locator west of Pasagshak Bay Road. Hold the single observation until the location is resolved.

The [USGS chronology in PP1791](https://doi.org/10.3133/pp1791), pp. 20–21, describes about 5 inches of coarse gray ash at Kodiak by the morning of June 7, then 4½ and 1½ inches through June 8. These are useful timing evidence but the account gives no tie to the specific 10-inch KOD measurement, and crews cleared the decks of the cutter Manning. Do not substitute the narrative depths for individual profile contacts. The June 9 Seldovia report repeats SEL.

Reviewed 27 December 2026 UTC. SHA-256 of the survey PDF is `8c1da9a98f6fea2d37152301d3376123d278a804b18ee395ff2c7948cdf77a87`, roads ZIP `1e27a0a6a251b46ad12f8035468202fd3ba428d89b2a85c2031e5a173c73ce55`, GNIS ZIP `f955feecacd4e62edb1b86f55cf490daba3c70c4433b191e5136f567483322ff` and Ugak HTML `2a8c255252ccbb25db6eae18ab2513a7dd181607b3f67d86679e3ec4f0f1529c`.

## Effect on the reconstruction

The [primary volume](../../../eruptions/novarupta-1912/README.md) rises from 28.08 to 30.11 km³. At the seven pits, the map gives 15.3–16.5 cm, below the five measured values. Geographic measured log loss rises from 1.549 to 1.576. Outer-band loss falls from 1.289 to 1.186. The sensitivity runs give 28.07 km³ without Kodiak’s seven additions, 30.10 with all seven, 30.09 without the two minima and 29.54 without the Saltery peat. The increase persists without the thickest peat record.

Sensitivity runs refit Steered Phase Shapes with 1,440 angles, 385 radii and the segmented volume estimator. Their common grid differs from the publication grid.
