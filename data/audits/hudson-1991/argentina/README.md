# Hudson Phase II in Argentina

[All decisions](../localities.csv) · [Transcribed reports](../../../sources/hudson-1991/Argentina-records.csv) · [Distances and neighbours](../probe-support.csv) · [Search record](../SEARCH.md) · [Sensitivity runs](../wrapped-sensitivity.csv)

The 13 December 2026 review adds **two fitted locations and 27 unfitted locality records**. Fifteen further entries track overlapping reports, regional observations and a shared range. The Argentine evidence extends well beyond the fitted network. It still leaves a gap between the inner survey and the Atlantic coast.

![Two fitted towns and the Argentine preservation transects in their regional context](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/hudson-1991/argentina/field-context.png)

The [map builder](../../../../benchmarks/hudson_argentina.py) plots the locality ledger in the vent-centred equal-area projection. Purple symbols show selected distant field reports. The three La María sections share one locality coordinate. The black and grey source symbols appear as dark and light blue here. Close inspection of the original overlapping markers is possible on the [reading cards](readings.md).

## Los Antiguos · H91-LA91

[Scasso and Carey (2005), printed p. 6](https://lajsba.sedimentologia.org.ar/lajsba/article/download/73/12-1#page=4) describe **8 cm at Los Antiguos** about 120 km downwind, with nine layers including three coarse pulses. The text cites [Scasso, Corbella and Tiberi (1994), Figs. 2–3](https://doi.org/10.1007/BF00304107). This is a local stratigraphic account of the 12–15 August 1991 fall. Use the explicit total once. No value comes from an isopach.

* The named settlement [GeoNames 3846484](https://www.geonames.org/3846484/) places it at 46.54892° S, 71.63120° W, about 126 km ESE. The field address is unknown. The nearest earlier mapped point H91-B09 is about 3.5 km away and reads 7 cm. There is no shared station identifier. Chile Chico is a separate town.
* [Wilson et al. (2009), GNS Science Report 2009/01](https://www.massey.ac.nz/massey/fms/Colleges/College%20of%20Humanities%20and%20Social%20Sciences/Psychology/Disasters/pubs/GNS/2009/SR_2009-01_Wilson_et_al_vulnerability_of_farm_water_supplies_to_volcanic_ash.pdf#page=20) give 20 cm in the village without an equivalent layer log. Keep this as H91-LA20 and substitute it in one refit. These two reports do not define the endpoints of a measured range. The 80 mm comparison used at [Craig farms 18–21](../../../sources/hudson-1991/Craig-B2.csv) cannot justify four more measurements.
* Two compilations also give 75 and 100 mm at Los Antiguos. An electricity review gives 80–100 mm. These are compatible in scale with the field section. None identifies another measured outcrop.

## Perito Moreno · H91-PM

[Craig et al. (2016), Table 8](https://link.springer.com/article/10.1186/s13617-016-0046-1/tables/8) place Perito Moreno and Los Antiguos in separate columns for **Hudson 1991**. The town estimates are **30–40 mm** and **75 mm** respectively. The host article concerns Cordón Caulle in 2011. The columns used here specifically compare older eruptions. The same comparison in [Craig (2015), PDF p. 98](https://ir.canterbury.ac.nz/server/api/core/bitstreams/3b2d8121-8706-49c8-abe5-641b7f31dcca/content#page=98) is a repeat.

Use the stated **3–4 cm** range at [Perito Moreno, GeoNames 3841475](https://www.geonames.org/3841475/) (46.59050° S, 70.92574° W). This is the settlement at the east end of the road, about 175 km from the vent. The source places the depth at one town and identifies the event. We infer Phase II from the southeastern location and regional stratigraphy. This is a **lower-confidence documentary estimate**. It lacks a street location, individual contacts, a measurement date and a report of local redistribution. It cannot validate the preservation of a particular 2020 pit. The nearest coherent-bed symbol S11 is about 19 km away. Keep the exact endpoints as one interval. Do not infer that the upper endpoint was reached.

The [Hayes cleanup table](https://ir.canterbury.ac.nz/server/api/core/bitstreams/e84b8425-ef3d-4b0b-acc4-3bf6536189d7/content#page=47) gives 20 mm in situ at Perito Moreno and 100 mm each at Los Antiguos and Chile Chico. Its [journal counterpart](https://ir.canterbury.ac.nz/server/api/core/bitstreams/74206ef4-73a9-4f7c-82cc-f751c130ac29/content#page=57) also gives 20 mm at Perito Moreno. The same number appears as a reference in Craig's farm row 22, which lacks a unique position. The [electricity report, Hudson section](https://www.massey.ac.nz/massey/fms/Colleges/College%20of%20Humanities%20and%20Social%20Sciences/Psychology/Disasters/pubs/misc/AELG19-Electricity_Comms_Ash_Impacts_20090511.pdf#page=51) gives 60 mm at Perito Moreno but places it only 120 km from the vent, inconsistent with the named town. Its 80–120 mm at Chile Chico brackets the existing 9 cm field reading. The repository copies could be checked as indexed page text for these alternatives. Full PDF access was unavailable. The principal interval comes directly from the full published Craig table. The [source ledger](../../../sources/hudson-1991/Argentina-records.csv) preserves each alternative at its reported scale. The presence of a town name alone cannot resolve which surface each survey sampled.

[Ciselli’s account](https://cuadernosculturalesdeseadenses.blogspot.com/2016/03/1991-el-volcan-hudson-por-pablo-ciselli.html) gives about 20 cm for the broad Perito Moreno–Los Antiguos corridor and 5 cm at the coast. Both are regional statements. The coastal accounts have no common station or assured date and remain separate.

## Effect of the town estimates

[Paired omission and substitution runs](../wrapped-sensitivity.csv) use one fixed ray toward Perito Moreno at 116.69° and 5 km spacing. Dropping both additions restores the original 121-station fitting hash. Dropping only Perito Moreno restores the [122-site intermediate revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/036e75974815b9e976ca98b0f07a38bf47bad9b9/eruptions/hudson-1991).

| Field choice | Median at Los Antiguos (cm) | Median at Perito Moreno (cm) | Sampled 1 cm reach (km) |
|---|---:|---:|---:|
| Accepted sites | 3.81 | 1.89 | 240 |
| Omit both Argentine settlements | 2.95 | 1.13 | 180 |
| Omit Perito Moreno | 3.09 | 1.22 | 185 |
| Use the Perito Moreno 2 cm estimate | 3.38 | 1.47 | 205 |
| Use the Perito Moreno 6 cm estimate | 4.33 | 2.55 | 300 |
| Omit Los Antiguos | 3.67 | 1.82 | 235 |
| Use the 20 cm Los Antiguos estimate | 4.16 | 2.13 | 260 |

The smooth median underestimates both accepted town observations. The source choice rests on the stratigraphy at Los Antiguos and the named range at Perito Moreno. Agreement with these fits is not independent validation. The Atlantic totals cannot be evaluated at either settlement.

## January 2020 preservation survey

[Streeter, Cutler and Lawson, report dated 11 March 2020, §4.3, pp. 11–12, Fig. 8](https://presentations.copernicus.org/EGU21/EGU21-209_presentation.pdf#page=12) covers two Argentine transects. The [St Andrews tables](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) supply the Chilean survey. We could not find the Argentine GPS and pit logs there or in the associated article and supplementary material available for review.

[Original Fig. 8](../../../sources/hudson-1991/Streeter-2020-F8.jpg) · [Numbered map](numbered.png) · [All 22 close-ups by ID](readings.md) · [Two symbol readings](../../../sources/hudson-1991/Streeter-2020-F8.csv) · [Checksums](checksums.json)

| Stops | Evidence | Decision |
|---|---|---|
| S01, S07, S11 | Black symbols on the Los Antiguos–Perito Moreno road at approximately 130, 145 and 159 km from the vent | Three preserved beds. H91-G01 records **22–60 mm (2.2–6 cm)** for the group once. |
| S06, S14 | Grey symbols along that road | Ash present without a coherent layer. |
| S02–05, S08–10, S12–13 | White symbols along that road | Nine inspections without visible ash. |
| S15–22 | Ruta 40 south of Perito Moreno | No coherent beds. Five grey symbols and three white. The text indicates four positive stops. Retain both accounts pending field IDs. |

Each black mark belongs to the reported range of **preserved** layers. The authors do not identify the endpoint owners or third reading. Applying the same interval to three independent fits would also require representative preservation at each pit. Wind redistribution can add or remove material, and the available records lack local contacts, surface histories and recovery thresholds. We can assign neither a direction of bias nor a numerical limit on original fallout. Keep the point locations linked to the group. Grey and white symbols do not establish zero fallout or a recognition ceiling.

### Recovering locations

Read the main panel only. Recheck the three overlapping outlines at S02–04 and the grey crescent at S06 beside S07 against the original pixels. These are repeat readings by one reader. From the top left, x increases right and y down. The 50 km ticks give E = −900000 + (x − 764) × 50000 / 368.5 and N = −1650000 − (y − 239) × 50000 / 369.5 metres. Invert the inferred South America Lambert conformal conic grid (ESRI 102015). The [three town checks](registration.csv) against [reference positions](../../../sources/hudson-1991/Argentina-controls.csv) differ by 140 m at Chile Chico, 176 m at Los Antiguos and 513 m at Perito Moreno. They constrain the northern edge only. A 16-pixel symbol spans about 2 km and the southern positions have weaker checks. Keep the unadjusted coordinates.

## Distal evidence and preservation

* The [August field report](https://volcano.si.edu/showreport.cfm?doi=10.5479/si.GVP.BGVN199108-358057) gives 1–2 cm on the Atlantic coast. [Naranjo et al., p. 32](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896) give over 3 cm around 560 km southeast. Wilson et al. report 2 cm. H91-R01, R02 and R09 retain these distinct geographic summaries. No named station ties them to the Commission's Puerto Deseado or Puerto San Julián endpoints. The secondary maximum around 500 km remains a regional check. The [distance table](../outer-evidence.csv) reaches 175 km at 1 and 2 cm on the lower endpoint of the Perito Moreno range. The last ≥4 cm observation remains Los Antiguos at 126 km.
* [Díaz-Zorita and Peinemann (1993), pp. 32–33](https://sedici.unlp.edu.ar/bitstream/handle/10915/118763/Documento_completo.pdf?sequence=1#page=3) identify CV2 at Los Antiguos and CV3 at Fitz Roy (about 457 km). The 8 cm bed in the same paper belongs to Quizapu at Trenel. Both Hudson samples lack a bed thickness. Link CV2 to its settlement and retain CV3 as occurrence evidence.
* [Frank (2011), PDF pp. 31, 62, 71, 87 and 90](https://sedici.unlp.edu.ar/bitstream/handle/10915/5318/Documento_completo_original.pdf?isAllowed=y&sequence=1#page=62) gives 2–6 cm at Cerro Tres Tetas Cueva 1, 1–2 cm at Casa del Minero 1, 1–3 cm at La Mesada and 4–7 cm for the ash-bearing guano at Cueva de La Ventana. H91-FR1–4 retain these spans and locality centres. The last three share the La María centre. Sheltering, interior thickening and host sediment prevent a one-sided transfer to open ground.
* [Douglass and Bockheim (2006), p. 294](https://doi.org/10.1016/j.yqres.2005.08.027) report widespread cover around 10 cm in the moraine area but only residual pockets a decade later. No individual pit inherits this estimate. Similarly the 60 cm proximal summary at about 25 km SE lacks a station.

The [reader](../../../../benchmarks/hudson_argentina.py) reconstructs these decisions and plates. The [previous 121-site release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7b455d243ae9319840431f0144d34ecb47a03f4d/eruptions/hudson-1991) retains the earlier maps and [input identities](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b455d243ae9319840431f0144d34ecb47a03f4d/data/audits/hudson-1991/provenance.json).
