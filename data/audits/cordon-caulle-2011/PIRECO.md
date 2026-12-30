# Pireco basin and Laguna Piré

**Four bank profiles and one interim ash depth** enter the [119-position survey](../../inputs/cordon-caulle-2011-angostura-reported.csv). The [phase register](../../inputs/cordon-caulle-2011-phases.csv) also resolves the basal A–B package at two existing sections. Its 399 rows represent 52 complete and 68 partial sections including the separate [plantation](FOREST.md) at the shared Meliquina position. The [fitting table](../../inputs/cordon-caulle-2011-angostura-fitting.csv) retains signed replay at 98 minima alongside 17 measurements, two intervals and two ceilings. The section model uses the phase evidence.

[Field ledger](angostura.csv) · [Source and input hashes](angostura-provenance.json) · [Earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0902c3de120f86c4fe9020507c06aec5a8f54754/data/inputs/cordon-caulle-2011-phases.csv)

## Four river banks

[Carrillo (2019)](https://hdl.handle.net/11336/83740), pp. 46–53, 59–62, 77–83, distinguishes the 2011 Puyehue–Cordón Caulle layer on the banks from loose material in the channels. The ten-stream design uses the gradient in **2011** tephra. In the Pireco sub-basin the author explicitly interprets the deposits as having undergone seven years of exposure in 2018 (p. 83). Pages 81–82 treat the April 2015 Calbuco fall separately, comparing stream responses before and after the eruption. The latter observations measure water or biofilm properties and give no Calbuco thickness.

The [earlier inventory](RIPARIAN.md#station-inventory-and-crosswalk) required a dated pre-Calbuco profile or a separate upper contact. The attribution in the full discussion, the ruler protocol on p. 53 and the agreement of all three repeated bank depths with the dated 2014 profiles support using the thesis directly. The ash column in Table 2.3 p. 61 has **one cell spanning both Max and Min** for each reach. Retain the published depth once. Neither a particular visit date nor a mean over three or five replicates can be assigned. Infer a complete local bed from direct measurement of the bank layer after activity ended. No truncation or channel sample is identified for these four readings. Soil exposure and sharp lithological changes are documented for the related campaign in [Díaz Villanueva et al. (2023)](https://hdl.handle.net/11336/233954), pp. 4–5. Individual intact contacts remain unverified. All four are undifferentiated with unknown phase composition.

| ID after PC-C19- | Mark in Fig. 2.2 | Table 2.3 reach | Table 2.2 visit window | cm | Nearest earlier station, km |
|---|---|---|---|---:|---|
| PU | a | Puyehue | Jan and Apr 2018 | 40 | GPS13, 0.308 |
| PA | b | Pantojo | Jan and Apr 2018 | 24 | M18-CS1, 0.506 |
| PII | c | Pereyra II | Oct 2014–Apr 2018 | 12 | 002, 1.411 |
| PI | d | Pereyra I | Jan 2014–Apr 2018 | 20 | 002, 0.478 |

* **Pereyra.** The two labels in Fig. 2.5 identify separate reaches 1.76 km apart. The paired tables give different elevations, catchments and flows. The April 2014 tick in Table 2.2 points to I. The thesis also discusses II in April 2014 comparisons (Figs. 2.13, 2.15), so visit timing cannot settle the later article's discordant site 1. Its 20 cm agrees with I but its 997 m and 55 L/s agree with II. Use both explicitly identified thesis rows and no added reading from that paper. The exclusion of I on p. 65 concerns phosphorus downstream from a meadow. It does not question the bank measurement. Test omission of both and seek separate dated field sheets.
* **Later ash and preservation.** Calbuco 2015 [R-C32](../../inputs/calbuco-2015-huechulafquen-reported.csv) gives 0.50 cm at distances of 10.11, 9.39, 6.72 and 5.29 km in table order. V-Cz.14 gives 2 cm on 29 April 2015 at 10.37, 9.66, 7.06 and 5.67 km. Contains data supplied by UKRI, [BGS 114389](https://webservices.bgs.ac.uk/accessions/item/114389), Van Eaton et al. Table S3 D16, [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The thesis p. 43 cites up to 0.5 cm at the pass and Villa La Angostura. These are scale checks only. Local Calbuco ash could slightly inflate the ruler depths, especially the 2018-only readings. No nearby amount is subtracted or transferred as a bound. Compaction and erosion could lower preserved depths. Test omission of the two later profiles, removal of all four and partial sections at the measured depths under loss alone.
* **Remaining six banks.** Keep e, g and h once at PC-DV14-2 to -4. The f reading of 40 cm at Totoral remains outside the survey. Pages 64–65, Fig. 2.10 show a bank affected by extensive accumulation around buried soil and vegetation and a choked channel. A separate local primary component cannot be identified in the river margin deposits. A field log separating transported material would change this decision. Goye and Casa de Piedra (i and j) retain printed zeros without detection limits.

## Resolving the reach positions

The [overview](RIPARIAN.md#recovering-the-bank-locations) uses large pointers. The detailed **Fig. 2.5** places sample centres on five separate stream segments. Use its red dots for a–d. The fifth gives a check on the earlier Pireco fix. The area of the first two dots is close to the pass. PU and PA are 908 m apart on distinct tributaries. The nearby forest and road samples have different observers, measurements and field settings. Their locations may overlap within the uncertainty. Checked all 114 earlier observations and all 96 ESM1 positions.

Use the [CONICET PDF](https://ri.conicet.gov.ar/server/api/core/bitstreams/81b90529-c159-4442-b39d-d64173a60820/content#page=53) p. 51 (PDF p. 53), rendered with `pdftoppm -singlefile -f 53 -l 53 -scale-to 3000 -png thesis.pdf map`. Crop the rectangle [320,2060) × [230,1780) from the top left and resize to 1100 × 980. All picks below are in this image, x right, y down. Mark diameter about 11 px, roughly 240 m. The map's bar labelled 2.8 km spans about 262 px, unreliable against the actual lake separations. Retain the explicit geographic controls. Datum unspecified, WGS84 assumed.

Use the [IGN WFS](RIPARIAN.md#recovering-the-bank-locations) requests as before, also with typeName `ign:lineas_de_aguas_continentales_intermitentes` and `ign:vial_nacional` in bbox −72.05,−40.85,−71.75,−40.63. Fit unweighted least squares separately for longitude and latitude on 1, x and y using controls 1–7. Positive distances in metres use WGS84 geodesics. The final four comparisons do not enter the fit.

| Feature and IGN gid | x,y | Lon | Lat | Error m |
|---|---|---:|---:|---:|
| 1 Upper lake centre 41504/41361 | 684,222 | −71.857 | −40.663 | 97 |
| 2 Lago Pire centre 41354 | 952,462 | −71.800 | −40.723 | 167 |
| 3 Rincón western tip 41333 | 999,549 | −71.796418 | −40.741634 | 142 |
| 4 Pireco–Pereyra junction 845730/839860 | 848,552 | −71.832154 | −40.737050 | 203 |
| 5 Puyehue–Pantojo junction 841021/842278 | 508,576 | −71.918541 | −40.724154 | 73 |
| 6 Pereyra junction 857483/850434 | 738,648 | −71.865813 | −40.746296 | 255 |
| 7 Headwater junction 836988/842669 | 633,517 | −71.885316 | −40.719217 | 114 |
| Check southern loop 865815 | 883,585 | −71.82569 | −40.74409 | 86 |
| Check fork 829786/847336 | 519,537 | −71.912579 | −40.717105 | 157 |
| Check west tributary 853903 | 663,285 | −71.865468 | −40.675512 | 75 |
| Check upper bend near 845730 | 815,482 | −71.845769 | −40.718437 | 739 |

```
lon = -72.0160792440 + 0.000250464311 x - 0.000052659367 y
lat = -40.5883297269 - 0.000047634893 x - 0.000193030237 y
```

[Numbered registration key](pireco-key.svg) · [Original stations](https://ri.conicet.gov.ar/server/api/core/bitstreams/81b90529-c159-4442-b39d-d64173a60820/content#page=53) · [Ruler readings](https://ri.conicet.gov.ar/server/api/core/bitstreams/81b90529-c159-4442-b39d-d64173a60820/content#page=63)

| Fig. 2.2 key | Fig. 2.5 x,y | Lon | Lat | Nearest IGN vertex, gid and m | Field / terrain m |
|---|---|---:|---:|---|---|
| a | 473,581 | −71.9282 | −40.7230 | 841021 · 171 | 1193 / 1207 |
| b | 510,598 | −71.9198 | −40.7281 | 842278 · 132 | 1174 / 1170 |
| c | 650,631 | −71.8865 | −40.7411 | 854410 · 100 | 997 / 990 |
| d | 730,638 | −71.8668 | −40.7463 | 857483 · 37 | 917 / 898 |
| e, check only | 834,522 | −71.8347 | −40.7288 | 845730 · 5 | 817 / 802 |

At a the equations give −71.928205°, −40.723012°. The rounded point inverts to (473.01,580.94). Mark a is west of the controls, b just outside the western edge and c near the southern edge. The largest independent residual is on the upper bend, where the exact match is least certain. The four new fixes shift by at most 149 m when omitting one fitted control and refitting. Allow roughly 1 km for generalized stream lines and unknown reach offsets. The fifth position is 279 m from the retained PC-DV14-2 location. Both agree at the supported resolution.

Positions from the original Fig. 2.2 pointers at a–d are (−71.9769,−40.7297), (−71.9409,−40.7516), (−71.9000,−40.7388), (−71.8630,−40.7471), respectively 4.18, 3.16, 1.17 and 0.33 km from the detailed marks. Terrain heights of 1268, 1457, 1106 and 908 m there disagree especially at Pantojo. Use these as a joint location sensitivity. No point was moved onto a river or road. Alternative heights are sampled with the [Terrarium convention](ANGOSTURA.md#position-warning-at-laguna-piré), zoom 14. The first two adopted fixes use tile 4918/10224, followed by 4920/10225 and 4921/10225.

### Visual replay

The same reader checked the numbered sample centres again in a nearest-neighbour enlargement of [425,935) × [430,695) of the resized panel and compared the original p. 61 cells with the extracted columns. The repeated picks agree within one pixel. To inspect unmarked cards and an open-ring overlay privately, use the raster above. Uara A. Carrillo, Universidad Nacional del Comahue, [CONICET licence](https://creativecommons.org/licenses/by-nc-sa/2.5/ar/). Only the independently calculated positions, a factual key and individual measurements are retained.

```python
from PIL import Image, ImageDraw

img = Image.open("map.png").crop((320, 230, 2060, 1780)).resize((1100, 980))
overlay = img.copy()
for key, (x, y) in zip("abcde", [(473,581), (510,598), (650,631), (730,638), (834,522)]):
    card = img.crop((x-55,y-50,x+55,y+50))
    card.save(key + ".png")
    card.resize((550,500), Image.Resampling.NEAREST).save(key + "-large.png")
    draw = ImageDraw.Draw(overlay)
    draw.ellipse((x-10,y-10,x+10,y+10), outline="white", width=2)
    draw.text((x+12,y-17), key, fill="white")
overlay.save("pireco.png")
```

## Laguna Piré

**Restore PC-C12-LP as an approximate locality.** In [Canafoglia et al. (2012)](https://hdl.handle.net/11336/150520) pp. 2–3, Fig. 1 and Table 1 site 1, the authors report about 30 cm at each sampling point five months after onset. Retain the [same interim minimum and wind qualification](ANGOSTURA.md) as at Tres Cerros and CPEM. Fig. 2 independently names sample 1. The unresolved position had prevented its use.

Carrillo Fig. 2.5 locates Laguna Piré at the outlet of the Pireco catchment west of Brazo Rincón. The independent IGN layer names this small waterbody **Lago Pire**, gid 41354. Keep the printed longitude 71°47′51″ W and latitude seconds 12″. Compare neighbouring minute values with the lake and Ruta Nacional 231. Distances are to the nearest vertices in those two layers. Elevations use Terrarium tiles 14/4924/10223–10227, pixel 106/92 for 42′ and 43′, 106/93 thereafter.

| South latitude | Lake km | Road km | Terrain m |
|---|---:|---:|---:|
| 40°42′12″ | 1.998 | 1.039 | 843 |
| **40°43′12″** | **0.168** | **0.033** | **797** |
| 40°44′12″ | 1.262 | 1.254 | 775 |
| Printed 40°45′12″ | 3.106 | 2.760 | 1129 |
| 40°46′12″ | 4.946 | 4.399 | 1639 |

The altitude of 777 m alone favours 44′. The place, road and three map offsets jointly favour **43′**, or −71.7975°, −40.7200°, 3.702 km north of print. At the [previous figure scale](ANGOSTURA.md#position-warning-at-laguna-piré) of 5 km per 57 px, take digit 1 at (608,659), pass (476,650), TC (737,701) and CPEM (756,711). East and north offsets from 1 to those three controls are (−11.58,0.79), (11.32,−3.68) and (12.98,−4.56) km. At 43′ the tabulated offsets using 84.5 and 111 km per degree are (−12.37,0.89), (11.29,−3.92) and (12.72,−5.03) km. All agree within 0.8 km. At 44′ all three north offsets shift by 1.85 km. The digit is large. The measurement surface and exact road offset are unconfirmed. Treat 43′ as an inferred correction with approximately 1 km uncertainty. The GPS fix remains unknown. Omit LP and shift it one kilometre north and south in separate tests. PC-GPS158 lies 896 m away with 29.3 cm minimum. No common sampling ID establishes a duplicate. The [Totoral lake core](RINCON.md) lies 2.43 km away and samples a different medium.

The [Esri imagery tile](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/14/10224/4924) at the inferred position, pixel 106/92, shows land beside the road north of the small lake. The image cannot date or locate the sampling. SHA-256 `3b69411617af5d42512a404c07474dd59eace647ed5cc44a80adc036ec8c1b58`. The catalogue's `geographic_mask` gives land for all five new fixes at GSHHG tiers f, h and i. All three classify the original LP coordinates as water. No shoreline adjustment.

## Unit I on the southeastern margin

Rechecked the [publisher's ESM1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-014-0898-3/MediaObjects/445_2014_898_MOESM1_ESM.docx) against [all 96 locations](layer-table.csv). All 21 fields in every row agree after trimming spaces. [Pistolesi et al. (2015)](https://doi.org/10.1007/s00445-014-0898-3) pp. 4–5 and 11 describe A and B merging downwind into a recognizable white pumice doublet. They can consistently recognize the pair within 50 km and estimate dispersal to about 60–70 km. The isolated layers are harder to distinguish. ESM2 gives chemical analyses.

At **026 and 027** (Word rows 27–28), ESM1 prints 0 under both A and B, **0.1 cm under A–B, 2.9 under C–F and 3 under A–F**. The positive combined readings close at both sites. A zero for each separately resolved bed can coexist with a small merged bed. Prefer the explicit paired measurement at the precision of the survey, with no individual split. Nearby GPS162 (row 76) gives 0.1 + 3.1 = 3.2 cm with dashes under A and B. It is a separate station 175 m from 026. The three distances from the catalogue origin are 63.36, 69.62 and 63.19 km respectively. At this scale, misidentification of the thin merged basal layer is possible. Retain the prior A–F-only partition as the sensitivity. The same-section survey minima stay at 9 and 4 cm. H and K at 026, K at 027, and the [late L evidence](RUTA215.md) are unchanged.

Keep 004 intact because the A–B range plus C–F only reaches the total at one endpoint. At GPS158 and GPS159 the mismatch and negative C–F [remain unresolved](README.md#unit-i). No other opening package in this review supplied two compatible positive subtotals for an additional split. Neither isopach distances nor site proximity supplied any thickness.

## Additional checks on 30 December 2026 UTC

* The [pair screen](../../../benchmarks/vent_ranges.py) uses all ten Table 2.1 distances ±0.05 km and a 1 km allowance for each position, a–d as above and e–j from the [overview](RIPARIAN.md#recovering-the-bank-locations). No range-difference or range-sum conflict remains at this resolution. Without the location allowance five differences fail, including d against c by 0.339 km. The source gives 28.9, 29.8, 32.0 and 34.2 km to the volcano for a–d. The catalogue origin gives 27.29, 28.18, 31.12 and 32.68 km. No common exact origin is inferred.
* In CONICET Digital, searches included “Puyehue 2011”, “Cordón Caulle tefra”, “arroyo Pantojo ceniza”, “Pereyra Pireco Puyehue”, “tefra Totoral”, “Pireco ash deposits”, “Laguna Piré”, “Calbuco 30 abril” and “Calbuco espesor cenizas”. No more precise bank register emerged. [Mauad et al.](https://hdl.handle.net/11336/24396), p. 68, describe six Ñireco River sites, but their 1.5–3.0 cm refers to Bariloche generally. [Ferreiro et al.](https://hdl.handle.net/11336/288882), p. 3, report about 30 cm along De los Siete Lagos without individual exclosure depths. [The GNS report](https://hdl.handle.net/11336/78121), §2 and Fig. 2.1, gives town estimates for Villa La Angostura, Bariloche, Jacobacci and San Martín. Do not duplicate them at interview or sample sites. [Toncek](https://hdl.handle.net/11336/302800) and the [offshore 41° S archive](https://hdl.handle.net/11336/162560) returned restricted files.
* Crossref and DataCite searches included Caulle 2011 lake cores, Nahuel Huapi, “Puyehue 2011”, “Calbuco 2015” and “Laguna Pireco”. OpenAlex rate-limited the full-text queries. The [Romero paper](https://hdl.handle.net/11336/295891) repeats the Route 215 lead. The CSIC journal returned HTTP 503. [Ferreiro's data](https://doi.org/10.5281/zenodo.19118203), [Giachetti's late unit](https://doi.org/10.5281/zenodo.24023327) and the [woodland plot archive](https://doi.org/10.5061/dryad.kf4t9) returned 403 from the data providers. Reopen with the FCP register, separate plot fixes or an isolated Unit IV log.
* For 22–23 and 30 April 2015, [Calbuco supplementary figures](https://doi.org/10.6084/m9.figshare.c.5112071) document lahars, pyroclastic density currents, rainfall and vegetation. [Supplementary Table 1](https://doi.org/10.6084/m9.figshare.14562291.v1) describes gas composition and temperature. The [Chilean thesis](https://hdl.handle.net/2250/176975) repeats the existing CALRO lead. No separate measured fall or dated third pulse was found. The two eruptions remain independent surveys.

The IGN layer identifiers and original controls permit replay without transferring GIS files. SHA-256 of the 30 December WFS responses and [terrain tiles](https://registry.opendata.aws/terrain-tiles/) follows. The article PDFs and other source files remain with their providers. The [Canafoglia source fingerprint](ANGOSTURA.md#source-checks) matched.

| Check | SHA-256 |
|---|---|
| Perennial lakes | `14f2e761745cded10f3e70e2c92b6381dfe642f3b8bf8af2dca259d74915f52f` |
| Perennial streams | `6814bfce9c0c3a435277cc77576aacb681ad3610518bf9767d3c254a80d4bd11` |
| Intermittent streams | `ea76469b82cdcaeef45c35a07532f4789d102a4e1c72de5c5f79238bb80cfa45` |
| National roads | `18da0758ef4aaf929b57b882c999f4db10fcb5bca50fd5cc4ec70f5bf6ac5da1` |
| 4918/10224 | `2077cb187a03f23a14a3794f9b647fddcb6511976abe87aeef3b846324b80e20` |
| 4920/10225 | `717744d6eb905b9859d3ed6b6ca83d878b5180afe12c48a677dab8816d57fd68` |
| 4921/10225 | `c24658ca207de7aa204d416aac5d910bafb00b81343b53cbf7601c97d01c500e` |
| 4922/10224 | `68707fa4f5fe56d7d49013cd408604980d3cbea68c6e7b0f531e9167e9fdd419` |
| 4924/10223 | `5148c4f0bf9bbdae64f0fd04ff7fc6f5190069213eadc4e368fe8913ac23fd10` |
| 4924/10224 | `882711202d91e640b41e571acf3af220fc6e2839193322ab4749716ef0d2ccff` |
| 4924/10225 | `240bb292320c58f47275d2efabe068d26c0ba6994169c1a42da3c19c7ecd58db` |
| 4924/10226 | `bdd1c90e332f26b1c99c89e53a6fe8050f0b1be442507366a62a50cb48548583` |
| 4924/10227 | `d71e5d484ec799a36495262633e288803aef045573348d6b1391380b117d98d8` |

## Effect on the reconstruction

Single predicts 26.29, 24.93, 23.77 and 23.84 cm against 40, 24, 12 and 20 cm at Puyehue, Pantojo, Pereyra II and I. It gives 36.70 cm at Laguna Piré, consistent with the interim minimum. The 1 cm line still reaches 455 km east-southeast and 1.766 of 3.077 km³ lies in the tail. The previous total was 3.048. Joint changes from 2.483 to 2.420 km³, including 0.122 unassigned. Its 2 cm reach contracts from 185 to 182 km. Recombining A–F at 026 and 027 leaves Single unchanged and gives 2.432 km³ in Joint.

| Alternative | Single km³ | Joint km³ |
|---|---:|---:|
| Omit four banks | 3.066 | 2.476 |
| Omit Puyehue and Pantojo | 3.086 | 2.431 |
| Omit both Pereyra reaches | 3.063 | 2.463 |
| Treat four banks as partial | 3.045 | 2.562 |
| Use Fig. 2.2 pointers | 3.066 | 2.413 |
| Subtract 0.50 cm from each bank as a Calbuco scenario | 3.078 | 2.418 |
| Omit Laguna Piré | 3.059 | 2.418 |
| Shift Laguna Piré 0.009° north or south | 3.072–3.080 | 2.419–2.420 |

The bank preservation assumption matters most for Joint. No Calbuco subtraction enters the release. On unchanged measurements with the revised fold assignments in both editions, Single mean absolute log error improves from 0.912 to 0.901 by block (42), but worsens from 1.735 to 1.793 distally (9). Joint changes from 0.761 to 0.739 by block and 0.737 to 0.736 distally.

[Case, scores and map](../../../eruptions/cordon-caulle-2011/README.md)
