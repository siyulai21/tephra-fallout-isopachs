# Mazama in the Blue Mountains and adjacent Oregon uplands

Twenty USDA field profiles extend the [354-station Paulina survey](PAULINA.md). The [374 reported stations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ecd19d9b042d6d702d07dd120a3fc203e53c2bfb/data/inputs/mazama-blues-reported.csv) give 53 measurements, 31 ranges, 131 minima and 159 ceilings. The [fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ecd19d9b042d6d702d07dd120a3fc203e53c2bfb/data/inputs/mazama-blues-fitting.csv) preserves the new ceilings. The [phase register](../../inputs/mazama-phases.csv) now holds 587 readings at 383 physical sections, 237 complete by observation or inference and 146 partial. [Field checksums](blues-provenance.json) · [Reconstruction and holdouts](../../../eruptions/mazama/README.md)

## Which horizons count?

The [field ledger](../../sources/mazama/blues-soils.csv) gives the actual horizon names, top and base, contact, slope, published positions and independent location checks. The [search ledger](../../sources/mazama/blues-screen.csv) links to the National Cooperative Soil Survey description for each pit and records the original HTML SHA-256. Read **Typical Pedon** for depths, **Type Location** for position and **Geographic Setting** for the assignment to Mazama. Check **Remarks** for which layers the surveyor groups as the ashy part. Harl, Deardorf and Bullroar are established series. The other 17 descriptions are tentative. Dates in the inputs are revisions. The field correlation supplies no independent eruption age.

Each section has litter or decomposed organic cover and a distinct lower transition. Take the mineral mantle once, conditional on retention of the whole local bed. Subtract the printed top from the base and multiply inches by 2.54. A soil property range across a series cannot replace those two contacts. The resulting **upper limits** include gravel, other mineral matter and any imported ash. They assume these additions and retained ash together occupy at least the original local bulk fall thickness after soil formation. Export, downward mixing or compaction could violate this assumption. These pits cannot distinguish basal ash, either pumice, divider ash, precursor material or airborne co-ignimbrite fines. Each contributes a single `undifferentiated_distal` row with unknown pulse attribution. The inference of complete local recovery applies to the enclosing package only.

| Soil and marker | Top–base | Ceiling (cm) |
|---|---|---:|
| Harl, over buried 2EBb | 1–25 in | 60.96 |
| Rebarrow, over 2Eb | 1–24 in | 58.42 |
| Sharpridge, over 2Eb | 1–16 in | 38.1 |
| Slaughterhouse, over 2Eb | 2–17 in | 38.1 |
| Stalter, over 2Eb | 2–19 in | 43.18 |
| Tertoo, on the relict terrace above 2Bwb | 1–18 in | 43.18 |
| Turpentine, above 2AEb | 2–24 in | 55.88 |
| Hophman, above 2Ab | 5–135 cm | 130 |
| Hudspine, above 2Btk | 3–66 cm | 63 |
| Pisgasha, above 2Ab | 1–135 cm | 134 |
| Pisgaspring, through 2Bt2 | 1–86 cm | 85 |
| Bullroar, above 2EBb | 3–20 in | 43.18 |
| Deardorf, above 2Eb | 1–17 in | 40.64 |
| Raggedrock, above 2EBb | 1–16 in | 38.1 |
| Threecent, AB and Bw above 2Eb | 1–19 in | 45.72 |
| Twobit, above 2Eb | 5–19 in | 35.56 |
| Nibolob, above Bt1 | 2–17 in | 38.1 |
| Nebopeak, above 2EAb in till | 1–11 in | 25.4 |
| Pinuscreek, above 2Eb | 1–13 in | 30.48 |
| Poguepoint, above 2BEb | 3–19 in | 40.64 |

**Contact checks.** At Hophman and Pisgasha the saturated interval ends at 125 and 130 cm respectively. Include the underlying brittle C2 through the abrupt boundary on buried soil at 135 cm as in the survey's diagnostic description. At Pisgaspring the ashy texture ends at 56 cm. The diagnostic description extends andic properties to 86 cm. Include all of 2Bt2 in the enclosing package despite the earlier change in parent material. At Hudspine the actual AB ends abruptly at 66 cm and includes gravel and cobbles. At Nibolob the survey identifies A and AB as a single ash-and-loess mantle with vitrandic properties. The loess fraction is unresolved. At Rebarrow the profile and the remarks both give 1–24 inches even though the general range for andic properties is only 14–21 inches. In the Twobit and Threecent remarks the lower Bw and upper AB labels respectively differ from the pedon labels. Use the physical log depths, which agree. Twobit in Grant County has no connection to the earlier British Columbia creek record.

The most vulnerable transfers are on Harl and Twobit (65% slopes), Stalter (50%) and Slaughterhouse (45%). Together these four test slope loss. Omitting all twenty returns the Paulina observations. No ash density, deposition efficiency or glass percentage adjustment is justified.

## Coordinates and independence

Four sites use the stated WGS84 GPS pairs. At Sharpridge, Slaughterhouse, Nibolob, Nebopeak and Pinuscreek convert NAD27 UTM zone 11 north using the [NOAA CONUS grid](https://cdn.proj.org/us_noaa_conus.tif). Compare with the published angular pairs transformed from NAD27. For the other eleven use the printed angular pairs as proxies, interpreting unsigned longitudes as west. Compare with the UTM coordinates as zone 11 north, provisionally WGS84. Agreement within 40 m across the 16 pairs checks transcription. The two formats may derive from one fix and unspecified datum can add further error.

The ledger compares each pit with the [BLM survey section](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/4) and [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/). The two section fractions measure position east and north within the WGS84 bounding rectangle. Values beyond 0–1 flag disagreement. Query layer 4 in the order of the first 17 ledger rows, skipping the duplicate section 9 and adding OR330150S0350E0SN090 (Vester) after Nibolob. Query the last three rows separately. Use `f=json`, `where=FRSTDIVID IN (...)` with quoted IDs, `outFields=FRSTDIVID`, `returnGeometry=true`, `outSR=4326`. Read the containing zoom-12 Terrarium pixel as 256R + G + B/256 − 32768 metres. The per-tile URLs and digests identify the checked terrain. USGS 3DEP also returned 1333, 1524 and 1759 m at Stalter, Turpentine and Pinuscreek. The remaining elevation queries timed out.

* Rebarrow is roughly 1.1 km south of section 4's lower boundary. The angular and metric pairs agree within 8 m and the terrain is 26 m below the field elevation. Retain the angular pair with at least the section discrepancy as location uncertainty. Stalter, Turpentine, Threecent and Poguepoint fall just beyond their southern section margins, by at most about 110 m in the rectangle check. Keep the paired positions.
* Pisgasha and Pisgaspring plot 152 m apart in the east half of section 9. Pisgaspring prints NE of SW, placing it farther west. Its GPS elevation check is within 3 m. Pisgasha's stated elevation is about 97 m below terrain. Keep the GPS locations with several hundred metres of uncertainty. Their very different slopes, texture, contacts and buried soils support independent pits. Bullroar, Twobit, Harl and Raggedrock also differ from terrain by 60–110 m. Allow for mapping and elevation errors, especially on steep slopes.
* The closest previous fitted observation is 18.655 km away (Sharpridge to B2020-073). No new station duplicates an earlier site. No geographic proximity is used to join phases.

SHA-256, in query order, is `224623da7dfc19c933c3a8b95a532dfe6bdee05e869e9c350242747ac84b53d6` and `3978adf51a0e1401e73e0a8469bc1e089394b48123b9d674961b5a861cd9a837`. The grid is `44611d823c48e5347500ee6afe40ff33d2b88cf817bf59f705ed4a4c3bd687d7`.

## Search and exclusions · 27 December 2026 UTC

The [same three SoilWeb indices and hashes](PAULINA.md#search-and-reproducibility--27-december-2026-utc) extend the earlier MLRA 6 search into uplands and receiving basins. Screened Washington, Idaho, Montana and Oregon in MLRAs 7–13, 24, 25, 43A–C and 44 for parent materials containing ash, tephra, pumice or cinders, excluding wash. Selected taxonomic class strings matching `ASHY|PUMICE|VITR|ANDISOL` or parent-material records explicitly labelled Tephra or Pumice. Added the remaining Washington and Oregon ash series in 10 and 43C and Oregon established or tentative series matching `ASHY|ANDISOL|VITR|MEDIAL` outside the parent-material set. Of 1,119 series attempted, 28 Oregon descriptions were unavailable. The text search for Mazama, Masama, Crater Lake and Sunset returned 90 descriptions including 11 name matches only. Three repeat Paulina stations, 20 enter here and 56 more have unresolved thickness or deposition. The other descriptions supplied no correlation by this search. The 28 unavailable names were ALKALIFLAT, BEGG, BURNTCABIN, DEEPOP, DOBSONSPRING, DOCKNEY, FORTCREEK, HACKLEBOY, HARPERVALLEY, HIGHDECK, LEGARD, LOSTHILL, MAUMED, MOCOSPRINGS, MOEO, MUTTONCAMP, OCHILLEE, PICKEDOVER, POLKBUTTE, PUMIRIDGE, SAGASHA, SCRATCHPOST, SHRUBBLE, SILVERSTAR, SINARG, SPANOCH, WILLIA and WOLFWIRE. A missed description leaves both attribution and depth open.

The [Mulvahill](https://soilseries.sc.egov.usda.gov/OSD_Docs/M/MULVAHILL.html) alluvial meadow has a buried ash-rich 2Bwb at 41–54 cm under thick clay and a separate ashy A1 at 0–10 cm. Retain 13 cm as a buried host width. Repeated ash deposition or remobilization prevents inferring how much fallout was originally retained. The general 10–50 cm gives burial depth. Bigwall ends in ash, and the 81–82 inch interval at Stirfry beneath peat does not expose the base. Cocolalla and Emdent in Washington are alluvial wetland profiles, still ashy at 150 cm. Reopen if primary contacts or redistribution estimates become available. Neither an exposed mineral surface alone nor a regional ash description resolves earlier exclusions at Wilt, Lundgren, Henkle or Fryrear.

Parallel searches for `Mazama ash lake core`, `cendres du Mazama lac` and `Mazama tephra pumice peat` encountered catalogue access or rate limits at USGS, OpenAlex and Crossref. The accessible paper collection returned Young and Buckland sources already in the [phase review](PHASES.md). No new station identification here resolves the Fort Rock cap, the Elkhorn ash or the reliability of a lower-pumice phase tie. The earlier exclusions and bounds remain in force. No interpolated thickness or contour was used.

## Survey sensitivity · 27 December 2026

The published Steered Phase Shapes estimate changes from 110.22 to **109.88 km³**. The field lies below all 20 new ceilings. Even the lowest, 25.4 cm at Nebopeak, exceeds the mapped 7.45 cm. These conditional bounds provide little information on the exact thickness. The diagnostic volume shifts from 110.19 to 109.85 km³. Omitting Harl, Twobit, Stalter and Slaughterhouse together gives 109.92 km³.

[Measured geographic log loss](../../../eruptions/mazama/results/steered-phase-shapes/README.md) improves from 1.772 to 1.748, yet nominal 95% coverage falls from 97.4% to 92.4%. Distal loss falls from 1.531 to 1.488.

Diagnostic refits use the same SPS policy and segmented thinning on 1,440 angles and 385 radii. They test sensitivity to field choices. Survey revisions can also change the holdout groups. Lower loss is better.

## Kidnapspring on a depositional backslope

The [NRCS Kidnapspring log](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KIDNAPSPRING.html) (tentative series, March 2013) changes the earlier [screening decision](../../sources/mazama/blues-screen.csv) for one mixed mantle. In *Geographic Setting* the survey identifies Mazama ash mixed with and overlying the Clarno Formation substrate on depositional middle to lower slopes and in basins. At the actual woodland pit the cover, change in texture and buried horizons support a **conditional upper bound**. Transport increases uncertainty. A depositional setting permits additional material to accumulate without requiring the local fall to be isolated from all colluvium.

Read *Typical Pedon* and *Remarks* together. The 29% northwest slope has 2 inches of litter, then ashy sandy loam A at 2–5 and Bw at 5–12 inches. Bw ends at a clear wavy contact on buried cobbly loam 2Eb, 12–15, above buried clay. The horizon log gives **25.4 cm** for A plus Bw. The surveyor names the same horizons in the diagnostic ash layer but gives **2–14 inches**. This second reading extends into the logged 2Eb. Use the wider enclosure, (14 − 2) × 2.54 = **30.48 cm**, once at [NRCS-KIDNAPSPRING](../../sources/mazama/kidnapspring.csv). The difference is a contact conflict. It establishes no positive floor. The general 8–14 inch range for andic properties supplies neither endpoint.

The complete section designation assumes that the package including added material covers the full original local fall in bulk thickness. Slope export, compaction or downward displacement beyond the package could defeat this interpretation. The date and correlation are inherited from the soil description. Individual climactic phases remain unknown. Check omission, 25.4 cm from the individual horizons and a weaker ceiling of 60.96 cm.

### The tract and the invalid angular entry

The print reads 49°35′17″ N, 6°83′44″ E. The longitude has invalid minutes. Both coordinates conflict with Crook County, Oregon. Use the *Type Location* in the Dutchman Creek quadrangle, SW of SW of SE, section 4, T12S R17E. In the [BLM section](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/4/query?f=json&where=FRSTDIVID+IN+%28%27OR330120S0170E0SN040%27%29&outFields=%2A&returnGeometry=true&outSR=4326) interpolate the four outer corners bilinearly at 9/16 east and 1/16 north. The tract centre is **44.5488625° N, 120.6948553° W**. Allow at least the roughly 145 m to a tract corner and additional survey error. At 210.63 km from the vent, the closest prior section is Crosswhite, 14.06 km away.

* The stated 3,920 ft is 1,195 m. [USGS 3DEP](https://epqs.nationalmap.gov/v1/json?x=-120.6948553&y=44.5488625&wkid=4326&units=Meters&includeDate=true) gives 1,222 m. Copernicus GLO-30 N44 W121 at zero-based row 1624, column 1099 gives 1,224 m. One cell north, still inside the tract, gives 1,211 m, a 36% grade and aspect 343°. Use centred differences at 30.88 m north–south and 30.90 cos(latitude) m east–west. Surface elevations and slopes can include trees.
* A possible explanation for the digits is truncated UTM notation. Crosswhite, in the same county, reports NAD27 zone 10 north to tens of metres. Reading 683440 E and 4935170 N by that convention gives 44.5482852° N, 120.6917855° W and 1,268 m. NAD83 would give 44.5465156° N, 120.6906873° W and 1,298 m. Both miss the tract by centre distances of 252 and 422 m. Neither interpretation is specified by NRCS. Retain the explicit land description.

### Comparison profiles checked on 30 December 2026 UTC

Search the USDA descriptions for “Mazama”, “mixed ash mantle”, “depositional”, “surface eroding” and “buried”. At [Cotay](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/COTAY.html) and [Cougarrock](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/COUGARROCK.html) the survey identifies mixed ash at 2–14 and 2–15 inches above buried 2Eb. Both descriptions explicitly identify surface erosion and Cotay adds mass failure risk. Retain these 30.48 and 33.02 cm mixed widths without a ceiling. The two location formats disagree with the cadastral tracts.

| Grant County profile | NAD27 UTM 11N east, north (m) | Converted position, N and W | Tract centre, N and W | USGS elevations in m, converted / tract / field |
|---|---|---|---|---|
| Cotay, T10S R34E §36 SE SW NE | 376375.6, 4947937.8 | 44.6759495, 118.5607697 | 44.6563332, 118.5617147 | 1900 / 1584 / 1591 |
| Cougarrock, T8S R35E §25 SE NW NW | 384410, 4966790 | 44.8469482, 118.4637120 | 44.8475757, 118.4512321 | 1555 / 1543 / 1538 |

Inverse project on Clarke 1866 and translate geocentric coordinates by (−8, 159, 175) m to WGS84 for this comparison. The native inverse agrees with the printed 44°40′34″ N, 118°33′35″ W and 44°50′49.6″ N, 118°27′45.6″ W within one second. The respective 2.18 and 0.99 km tract disagreements exceed plausible datum effects. Prefer the tract at Cotay provisionally. The Cougarrock elevation cannot resolve the discrepancy.

The [Ochoco](https://soilseries.sc.egov.usda.gov/OSD_Docs/O/OCHOCO.html) cultivated terrace has a 0–16 inch mantle with no intact roof demonstrated. The T14S R15E §13 offset, 1,600 ft north and 2,200 ft west of the southeast corner, gives 44.3528283° N, 120.8749570° W and 902 m, within the stated elevation band. Keep the exposed mantle outside the fit. Meaufun lacks an equivalent buried break. Crackercreek, Norlo and Btree are associated ash soils with no Mazama assignment established at the named type pits. The [Neotoma](https://api.neotomadb.org/v2.0/data/dbtables/chronologies?limit=5000&offset=0) notes search for “Mazama”, “ash” and “tephra” also revisited Davis Lake chronology 296, the Cygnet fen 287 and Slough Creek 1182. The first repeats the existing 6 cm envelope and the other two still lack independent bed contacts. Further work needs dated field profiles, the original location sheet or new evidence of retention. [Source and terrain hashes](rainier-guide-provenance.json)
