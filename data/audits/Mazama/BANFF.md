# Four Bow River exposures near Banff

[R. A. Kostaschuk (1980), Late Quaternary history of the Bow River Valley near Banff, Alberta](https://doi.org/10.11575/PRISM/22723), University of Calgary. Reopened the four exposures in the [lake transect ledger](LAKE-TRANSECT.md). [The scan](https://ucalgary.scholaris.ca/server/api/core/bitstreams/5b1aaad9-ea4a-43b6-91b0-a60e8550a0a1/content#page=15) has eight preliminary pages before printed p. 1. Read the section text against the scans. In particular, p. 30 reads 14 cm at 145 cm despite errors in the [library OCR](https://ucalgary.scholaris.ca/server/api/core/bitstreams/28e2607b-c921-437c-a522-a9cf1a4b867d/content). The figures stay with the university.

|K1980 suffix|Printed pages|Preserved Mazama thickness and basis|Figure 1 position in pixels|
|---|---|---|---|
|FAN|25–26, 30, 58|10 cm at 150 cm in the roughly 3 m loess cover of the largely inactive dissected fan. The author assumes Mazama.|1375,1018 on the south bank opposite Carrot Creek by the leader tip|
|DUMP|21, 29, 32–33, 62|8 cm at 109 cm in 2.5 m of loess at Old Banff Dump. The 10 cm bed at 40 cm belongs to Bridge River. Only the upper bed has an assay.|967,610 at the historic exposure southwest of the distinct Banff City Dump|
|CASCADE|19–21, 30–31|14 cm at 145 cm within 185 cm of loess at the west end of a gravel pit. The upper 5 cm at 72 cm belongs to Bridge River.|1053,269 at the Cascade fire road locality, checked against Ls in Fig. 6|
|RIDGE|33–34, 64|10 cm at 150 cm within 3 m of laminated aeolian sand, north of the railway station near the recreation centre.|742,735 from the Rg area in Fig. 6 at about 730,745 registered locally by the railway and nearby roads|

Each is one buried ash layer with overlying and underlying sediment. Treat the reported width as the locally preserved undifferentiated bed and the only reported Mazama ash at the exposure. No internal division, missing top or base, numerical bound or independent second Mazama fall appears in these profiles. Wind, slope processes, compaction and minor fluvial redistribution can alter the preserved thickness. Fig. 5 counts 11 Mazama-type and three Bridge River-type magnetite grains at the lower Cascade bed and two and 13 respectively at the upper one. The criteria overlap (pp. 19–20). The other three lower beds lack this test. Check sensitivity without those three and without this group.

**Location procedure.** Figure 1 (p. 7, PDF 15) and Figure 6 (p. 23, PDF 31) rendered uncropped with pdftoppm -scale-to 1830 at 1830 × 1404 pixels, origin upper left. These are landform proxies. Allow roughly 1 km for cartography, uncertain exposure within each landform and changes since fieldwork. The text gives 1,359 m at the ridge. The SRTM 30 m spot elevation through OpenTopoData is about 1,391 m at the proxy and 1,386 m at the station. This difference limits topographic precision. No shift was applied to force agreement.

[© OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright), API 0.6, 29 December 2026 UTC. The railway station is a node. The other controls are ways, using river mouths or the midpoint between bridge endpoints. Transform lon, lat from WGS84 to UTM 11N (EPSG 32611). Unweighted least squares gives east + i north in metres as (14.92391849 − 0.32896351i)(x − iy) + 588533.64088 + 5682641.51477i. Invert UTM at the four positions above and round to four decimals.

|Control|ID|x,y|Longitude|Latitude|Residual m|
|---|---|---|---|---|---|
|Station|263427639|763,760|-115.5761548|51.1817533|160|
|Spray mouth|328273585|846,878|-115.5582458|51.1659443|67|
|Forty Mile highway|202611392|827,660|-115.5534241|51.1954853|419|
|Cascade highway|583770676|982,540|-115.5283541|51.2081177|336|
|Cascade mouth|48295856|1229,868|-115.4790835|51.1657401|261|
|Carrot railway|151537871|1415,997|-115.44009995|51.14850175|295|
|Carrot highway|48373692|1461,981|-115.4285651|51.1500803|199|
|Carrot mouth|151537881|1384,1008|-115.4374231|51.1420321|578|
|Cascade upper crossing|48374660|1083,273|-115.49922855|51.24732025|233|

The RMS residual is 317 m. Omitting each control in turn moves any candidate by at most 175 m. The 137 pixel bar labelled 2 km scales to 2.045 km. None of the positions uses modelled thickness.

The four exposures are at least 3.84 km apart. The nearest of 392 previous survey sites and 401 phase sections for all four is B2020-250 Johnson Lake at 6.47, 3.13, 5.74 and 6.64 km respectively. Checking 790 ledger entries and 293 Buckland rows places the old unquantified B2020-249 Banff occurrence only 143 m from RIDGE. Treat these as possible matches and count one reading. B2020-248 Banff Hot Springs has no thickness and lies at least 4.37 km away.

**Other reports checked.** The dissected fan north bank (pp. 26, 59) gives 80 cm as depth in silt with surface disturbance. Carrot Creek has only a thin, uncertain younger ash with mixed grain counts (pp. 21, 27). Banff City Dump, Minnewanka and Banff Avenue are separate localities (pp. 22, 31, 33). The point bar and channel evidence (pp. 34, 38–39) supply no additional bed width. SS4 at 1.25 m in Fig. 5, about 1.2 m in the text, gives a horizon depth (pp. 44, 86). SS3 and Aug8 concern Bridge River. No amount was inferred from an age, sample depth, regional thickness or absence. University of Calgary Scholaris searches for “Mazama ash” and “Kostaschuk” provided the original local sections. A DataCite search pairing “Banff” and “Mazama” timed out.

## Sensitivity of the Bow River extension

The [four readings](../../sources/mazama/banff.csv) take whole-section SPS from 137.46 to 147.25 km³ and joint from 137.44 to 143.56. Omitting FAN, DUMP, CASCADE and RIDGE separately gives whole volumes of 145.03, 145.51, 144.01 and 145.00. Treating all four as minima gives 147.91 whole and 152.17 joint. None of these tests rules out local enrichment of the beds. The whole model estimates just 3.4–3.6 cm here against 8–14 cm recorded. The four sites share a field campaign and preservation setting. Distal measured log loss rises from 0.918 for 25 cases to 0.950 for 28. Interpret this as a changed evaluation set, with substantial local disagreement.
