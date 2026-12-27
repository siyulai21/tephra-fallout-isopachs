# Okmok II · a second account of the northern pumice

27 December 2026 UTC · [Survey and registration](README.md) · [Figure marks](marks.csv) · [Field records checked](geodiva.csv) · [Section decisions](ledger.csv)

**Larsen reports at least 134 cm of Okmok II rhyodacite fall at Reindeer Point.** This supersedes the occurrence-only judgment about 00JLOK42 in the [Appendix C screen](other-stations.csv). A separate exposure from the mapped north type cannot be established. Keep the better resolved A1 and A2 record at OK-A01 for the published survey and test the field minimum as a replacement. There are still 41 section positions, 140 phase readings and 34 combined constraints.

## Identity, facies and registration

* [AVO GeoDIVA sample 1125, 00JLOK42B](https://avo.alaska.edu/geochem/sample/1125). J. F. Larsen's 2000 field description identifies juvenile pumice from a coarsening-upward rhyodacite fall, gives a minimum thickness of 134 cm and explicitly identifies Okmok II, approximately 2,050 BP. Use a partial lower bound if included. The reverse grading suggests A1, possibly together with A2. The sample description lacks a boundary between them and does not establish the upper contact. It supplies no separate B1, B2, C1, C2 or C3 measurement.
* [Station 31102, 00JLOK42](https://avo.alaska.edu/geochem/station/31102) gives 53.54081° N, 168.14311° W (NAD83), marked as a non-default location in a stream cut with both caldera sequences. [Larsen et al. (2023), Appendix C](https://doi.org/10.14509/31015), CSV lines 49–50, give 168.14309° W, about 1.3 m away. Use the station fix in the sensitivity. The station covers multiple exposures, since [A](https://avo.alaska.edu/geochem/sample/1126) comes from across the creek. [C](https://avo.alaska.edu/geochem/sample/1124) is Okmok II ash flow, [D](https://avo.alaska.edu/geochem/sample/1123) an older surge. No other depth at this station can be added to B.
* [Burgisser (2005), pp. 498–503, Figs. 1–5](https://doi.org/10.1007/s00445-004-0391-5). The station lies about 160 m from C01, the adopted OK-A01 position, and 314 m from the centre of the original A01 star. These offsets fall within the scale of the north type symbol, 40–52 pixels across at about 18 m per pixel. The B and C positions elsewhere match closely, while the A symbols show additional displacement. Fig. 1's AOK131 near Ashishik farther east and the composite Fig. 2 give no unambiguous field code for this face. The original article checked against the [hash receipt](provenance.json) matches exactly.
* Both accounts describe early pumice with basal coarsening. The north type gives A1 34 cm and A2 80 cm. The late C1 and C3 each have a ceiling of 1 cm there. The resulting 114–116 cm bracket conflicts with the new minimum. The sites could sample different faces, or the visits could use different contacts. Neither the coordinate precision nor the facies distinguishes those explanations. Retaining both would risk duplicating the same early fall. Do not average the accounts, combine the minimum with C01 limits or carry the station coordinates onto the type section.

## Effect of replacing the type section

An independent SPS check uses 1,440 angles and 385 radii with the same anchored segmented thinning procedure. Change only the northern record and recompute the anchor. The replacement fits the minimum at its endpoint. These runs assess local sensitivity under this diagnostic model. They leave the published Regional Reach fit unchanged.

| Northern record | Sites | Anchor (cm) | Integrated volume (km³) |
|---|---:|---:|---:|
| Original OK-A01 | 34 | 4 | 0.27782 |
| Omit OK-A01 | 33 | 4.757 | 0.25409 |
| Replace OK-A01 with 00JLOK42B, ≥134 cm | 34 | 4.757 | 0.25453 |

The replacement and omission differ by 0.00044 km³. Both change the anchor and reduce the integral by about 8.4–8.5% relative to the original diagnostic. That comparison alone cannot resolve the identity of the exposure.

## Station and sample search

The [station and sample index](geodiva.csv) joins the State of Alaska, Department of Natural Resources, Division of Geological & Geophysical Surveys [RI 2023-1 Appendix C](https://dggs.alaska.gov/webpubs/data/ri2023_001_Appendix_C_Stations_and_samples.zip) with AVO GeoDIVA by numeric identifier. Selection and interpretation are ours. No state endorsement is implied. ZIP SHA-256 is `f3f5ef0480dbc841d9f02083c5ab9d0509cc0691004129e95f79185cf604c04d`.

Group the 31 citation rows with `FinalUnit=Hcfe2` and `SampleTypeID=Tephra Fall` into 25 samples at 19 stations. Read the station and sample descriptions, all 107 other linked samples at those stations and the 22 remaining station descriptions with an Hcfe2 record regardless of sample type. The 173 URLs and response hashes document this retrieval. Line references count the CSV header as line 1 and include all citations for the relevant station or sample ID. A blank means there is no matching row in Appendix C. AVO pages are live and their HTML may change. Also checked station descriptions in GM_Stations.dbf from the [GeMS shapefile package](https://dggs.alaska.gov/webpubs/data/ri2023_001_geologic-map-of-okmok-volcano.zip), outer ZIP SHA-256 `10a514f7a38218acd4789a45e8cf5f4e0b18f125988799c93f8a805d64bc7e96`.

| Locality | Reason for withholding additional depths |
|---|---|
| 98JLOK4B and 99JLOK4B | Both identify basal pumice at site 4g. Retain the [Ashishik substitution checks](README.md#other-records-and-search-limits) at OK-A02. |
| 98JLOK6Ha and Hb | Current AVO descriptions specify coarse andesitic fall. Camp Creek also exposes ignimbrite. Neither description gives a depth tying the sampled scoria to Byers's older measurements. |
| 04JLOK018 and 04JLOK037 | The metre above rhyodacite is a sampling offset. The 2 mm to 1 cm at 037b describes grain size. The 037e1 and e2 analyses split one sample. The text identifies andesite fall despite a current classification. |
| 16JFLOK004 and 16JFLOK011 | The 15 cm maximum in 004E refers to a clast. Wavy layering at 011C could indicate surge. D describes upper lapilli fall. No separate thicknesses appear. |
| 00JLOK29G, 04JLOK045 and 04NYOK012 | Respectively Middle Scoria clast dimensions, a flow height and 2 m welded bombs. |

## Lake, marine and archaeological checks

[Black (1975), Table 1 and pp. 163–164](https://doi.org/10.14430/arctic2830) assigns the 10–20 cm Ash III over the Anangula occupation horizon to caldera activity. The charcoal chronology places it about eight millennia ago. The broader 20–30 cm sequence includes the underlying fine ash. Neither identifies the 43 BCE fall. Ash IV is tabulated around 3,000 radiocarbon years BP and the Airport Lake sequence supplies no secure tie. The [article](https://journalhosting.ucalgary.ca/index.php/arctic/article/download/65882/49796) has SHA-256 `4ae0e697fff343b6580362d5e8059c5b02ec04f6e33f38a2f02e75799076387b`.

Crossref and DataCite searches covered Umnak, Fort Glenn, Unalaska, Holocene lake sediment, Bering Sea ash cores, Hcfe2, AOK86, AOK131, 16JFLOK011 and Окмок пепел Умнак керн. Old Crow and the Chukchi Sea Aniakchak marker predate this eruption. No verified Okmok II bed thickness emerged from a receiving archive. The [1946 field report](https://doi.org/10.3133/70210288), [Larsen et al. (2007)](https://doi.org/10.1029/172GM24) and [Bering Sea lead](https://doi.org/10.1002/essoar.10506702.1) remain leads without a recovered section table in this pass. The [earlier search](README.md#other-records-and-search-limits) describes the ice record and unmeasured later fallout.
