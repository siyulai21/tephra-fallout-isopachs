# Hudson Phase II in Argentina

[All decisions](../localities.csv) · [Transcribed reports](../../../sources/hudson-1991/Argentina-records.csv) · [Distances and neighbours](../probe-support.csv) · [Search record](../SEARCH.md) · [Sensitivity runs](../wrapped-sensitivity.csv)

The 13 December 2026 review adds **one fitted location and 27 unfitted locality records**. Six further entries track overlapping reports, regional observations and a shared range. The Argentine evidence extends well beyond the fitted network. It still leaves a gap between the inner survey and the Atlantic coast.

## Los Antiguos · H91-LA91

[Scasso and Carey (2005), printed p. 6](https://lajsba.sedimentologia.org.ar/lajsba/article/download/73/12-1#page=4) describe **8 cm at Los Antiguos** about 120 km downwind, with nine layers including three coarse pulses. The text cites [Scasso, Corbella and Tiberi (1994), Figs. 2–3](https://doi.org/10.1007/BF00304107). This is a local stratigraphic account of the 12–15 August 1991 fall. Use the explicit total once. No value comes from an isopach.

* The named settlement [GeoNames 3846484](https://www.geonames.org/3846484/) places it at 46.54892° S, 71.63120° W, about 126 km ESE. The field address is unknown. The nearest earlier mapped point H91-B09 is about 3.5 km away and reads 7 cm. There is no shared station identifier. Chile Chico is a separate town.
* [Wilson et al. (2009), GNS Science Report 2009/01](https://www.massey.ac.nz/massey/fms/Colleges/College%20of%20Humanities%20and%20Social%20Sciences/Psychology/Disasters/pubs/GNS/2009/SR_2009-01_Wilson_et_al_vulnerability_of_farm_water_supplies_to_volcanic_ash.pdf#page=20) give 20 cm in the village without an equivalent layer log. Keep this as H91-LA20 and substitute it in one refit. These two reports do not define the endpoints of a measured range. The 80 mm comparison used at [Craig farms 18–21](../../../sources/hudson-1991/Craig-B2.csv) cannot justify four more measurements.
* The [omission run](../wrapped-sensitivity.csv) recovers the previous input hash. At the settlement, omitting the point gives 2.95 cm modeled median, including 8 cm gives 3.09 cm and substituting 20 cm gives 3.61 cm. The smooth field still underpredicts the section. The evidence for the choice is stratigraphic.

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

* The [August field report](https://volcano.si.edu/showreport.cfm?doi=10.5479/si.GVP.BGVN199108-358057) gives 1–2 cm on the Atlantic coast. [Naranjo et al., p. 32](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896) give over 3 cm around 560 km southeast. Wilson et al. report 2 cm. H91-R01, R02 and R09 retain these distinct geographic summaries. No named station ties them to the Commission's Puerto Deseado or Puerto San Julián endpoints. The secondary maximum around 500 km remains a regional check. The [distance table](../outer-evidence.csv) stops at about 126 km for fitted beds ≥1 cm.
* [Díaz-Zorita and Peinemann (1993), pp. 32–33](https://sedici.unlp.edu.ar/bitstream/handle/10915/118763/Documento_completo.pdf?sequence=1#page=3) identify CV2 at Los Antiguos and CV3 at Fitz Roy (about 457 km). The 8 cm bed in the same paper belongs to Quizapu at Trenel. Both Hudson samples lack a bed thickness. Link CV2 to its settlement and retain CV3 as occurrence evidence.
* [Frank (2011), PDF pp. 31, 62, 71, 87 and 90](https://sedici.unlp.edu.ar/bitstream/handle/10915/5318/Documento_completo_original.pdf?isAllowed=y&sequence=1#page=62) gives 2–6 cm at Cerro Tres Tetas Cueva 1, 1–2 cm at Casa del Minero 1, 1–3 cm at La Mesada and 4–7 cm for the ash-bearing guano at Cueva de La Ventana. H91-FR1–4 retain these spans and locality centres. The last three share the La María centre. Sheltering, interior thickening and host sediment prevent a one-sided transfer to open ground.
* [Douglass and Bockheim (2006), p. 294](https://doi.org/10.1016/j.yqres.2005.08.027) report widespread cover around 10 cm in the moraine area but only residual pockets a decade later. No individual pit inherits this estimate. Similarly the 60 cm proximal summary at about 25 km SE lacks a station.

The [reader](../../../../benchmarks/hudson_argentina.py) reconstructs these decisions and plates. The [previous 121-site release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7b455d243ae9319840431f0144d34ecb47a03f4d/eruptions/hudson-1991) retains the earlier maps and [input identities](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b455d243ae9319840431f0144d34ecb47a03f4d/data/audits/hudson-1991/provenance.json).
