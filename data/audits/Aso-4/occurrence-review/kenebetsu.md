# Aso-4 in the Kenebetsu district · 30 December 2026 UTC

[Directional SPS sensitivity and matched holdouts](../../field-checks-2026-12-30.md)

[Miyata, Yamaguchi & Yazaki (1988), *Geology of the Kenebetsu district*, pp. 14–17](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02010_1988_D.pdf#page=20), 計根別地域の地質, Geological Survey of Japan, 1:50,000 sheet Kushiro (2) 10, GSJ 02010. [Field register](kenebetsu.csv) · [Marked logs](kenebetsu-logs.png) · [Marked map](kenebetsu-sites.png) · [Hashes](umagaeshi-provenance.json)

## Which beds belong to the eruption?

Figure 14a ties the white Aso-4 fall ash across three columns in the lower Nakashunbetsu succession. The authors designate Betsukai (3) as the type section for the lower part on p. 15. The **12–15 cm** description on p. 16 cites Fig. 15, a photograph at 3. The glass micrographs in Plate IV, 1–2 also come from 3. Attribute that range once to 3 by inference. The description does not list separate widths at 1 and 2. Both look thinner in Fig. 14a.

Above weathered Nl-e, the bed consists mainly of thin bubble-wall shards with refractive index around 1.508, plus minor plagioclase, pyroxene and amphibole. The authors correlate it to Shari Aso-4 by glass index and major elements. Table 3 gives two local glass populations (mean K₂O 3.67 and 3.57 wt%, n = 20 and 3). They do not resolve separate thicknesses. Retain the catalogue eruption age of 86.4 ± 1.1 ka. The report cites a historical estimate of about 70 ka without dating these outcrops.

Exclude the roughly 5 mm iron oxide and organic parting above the ash and the overlying metre-scale Nl-d. The authors describe erosion at the **top of Nl-d**. Both contacts of Aso-4 appear in all three logs. Infer locally complete, undifferentiated distal beds, with unknown phase contributions. This is least secure at 1, where little of the underlying succession is shown. Sites 1 and 2 depend on the authors’ correlation lines, without a separate glass analysis at each.

The Aso-4 tie ends at 3. Columns 4–15 provide no separate width or defensible absence. The Spfa-1 sample at 5 and KPfl-I analyses at 16–17 belong to other eruptions. Use the numbering in Fig. 14b throughout, as Fig. 5 has its own key. The [Shikotsu review](../../shikotsu-1/konsen.md) discusses deformation higher in this sequence. No zero or thickness bound follows for Aso-4 from those logs.

## Reading Fig. 14a

In both source images, pixel centres start at (0,0) at upper left, x rightwards, y downwards. The vertical metre bar spans y = 749–1042 (293 px). Read the lower rule of the upper doublet at 1 and 2 to exclude the parting. Each site link shows the original contacts beside its map dot.

| Evidence | Top and base y | Drawn width | Adopted cm | Basis |
| --- | --- | ---: | ---: | --- |
| [HOK-KEN-1](kenebetsu-1.png) | 387 to 417 | 30 px | 9–12 | Scaled |
| [HOK-KEN-2](kenebetsu-2.png) | 429 to 445.5 | 16.5 px | 4–7 | Scaled |
| [HOK-KEN-3](kenebetsu-3.png) | 385 to 419–424 | 34–39 px | 12–15 | Printed range |

At 1 and 2 allow 1.5 px per endpoint for line width and picking, including the ruler. For width d in pixels round 100(d − 3)/296 down and 100(d + 3)/290 up to whole centimetres. These are interpretive intervals. They cannot bound all drawing errors. At 3 the graphic gives 11.6–13.3 cm and supports the attribution of the written range. Beneath it Nl-e1 (467–534) and four Nl-e2 units (757–863) scale to 22.9 and 36.2 cm against 22 and 35 cm in the text. At 2 the weathered succession (445.5–1115) gives 2.29 m against 2.3 m by auger, but the underlying sand (1115–1157) scales to 14 cm against about 20 cm.

To check the visual picks, count rows with over 49% black pixels in x = 28–82, 177–225 and 325–375 respectively. These recover the doublets at 385/387 and 427/429 and the two-pixel basal line at 445–446. A second reading of PDF leaf 20 rendered with Poppler at 2200 px long edge gave approximately 22, 13 and 24–29 px against a 212 px metre. Both checks use the same reader and figure.

## Locating Fig. 14b

The dots are the only station fixes used. Fit unweighted affine longitude and latitude to the five graticule crosses in bold. Other intersections check the fit. Infer the eastern meridian by continuation of the 15′ spacing.

| Latitude N | 144°30′ E | 144°45′ E | 145°00′ E | 145°15′ E |
| --- | --- | --- | --- | --- |
| 43°40′ | **53,75** | 457,77 | **862,76** | — |
| 43°30′ | 50,435 | 455,438 | 864,437 | **1257,434** |
| 43°20′ | **48,800** | 455,798 | 866,795 | **1261,794** |

    lon = 144.4667302263 + 0.0006198247449339 x + 0.000004010523694864 y
    lat =  43.70215966426 − 0.000001426190263633 x − 0.0004616033745151 y

Assume the historical Tokyo datum for this 1988 map. Convert EPSG:4301 to EPSG:4326 longitude first with PROJ, Bessel to WGS84 via geocentric translation (−146.414, +507.337, +680.507 m). Taking the grid literally as modern coordinates shifts all three points by 431–434 m.

| Site | Dot x,y | Literal longitude, latitude | Adopted longitude, latitude |
| --- | --- | --- | --- |
| 1, western exposure | 367,659 | 144.69684884, 43.39743963 | 144.69278, 43.39994 |
| 2, road junction SE of Nishi-Shunbetsu | 631,713 | 144.86069914, 43.37213653 | 144.85662, 43.37464 |
| 3, Betsukai | 1057,653 | 145.12450385, 43.39922518 | 145.12040, 43.40174 |

Fit residuals reach 195 m. Held-out residuals in table order are 82, 150, 85, 336, 160 and 547 m. Fitting all intersections moves the dots by at most 173 m. The 10 km bar spans about 202 px and the dots about 13 px. Allow roughly 1 km positional uncertainty. The [GSI town office](https://msearch.gsi.go.jp/address-search/AddressSearch?q=別海町役場) at 145.1173283, 43.3940015 is 0.89 km from 3, a locality check only.

The closest of the 131 prior sections to each is HOK-IZUMIKAWA (HK-12), respectively 4.98, 13.83 and 35.42 km away. Keep the several-millimetre bed at Izumikawa distinct from 1 despite the thickness contrast. Fig. 14b places 泉川 south of 1 near 4 and 5. Cross-checks of the [GSJ](gsj-crosswalk.csv) and [Rougier](rougier-crosswalk.csv) inventories, plus Japanese searches for 別海, 中春別 and 根釧 in combination with 阿蘇4 or テフラ, gave no firmer station table for 1–3.

## Figure credit and reproduction

Source of [Fig. 14a](../../../sources/aso-4/kenebetsu-14a.png) and [Fig. 14b](../../../sources/aso-4/kenebetsu-14b.png) is the Geological Survey of Japan, AIST, Miyata and colleagues (1988), cited above. See [GSJ terms](https://www.gsj.jp/en/license/index.html) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The rotation, tonal inversion, crops, coloured marks, English labels and interpretations here are the catalogue’s own.

    pdfimages -f 20 -l 21 -png GSJ_MAP_G050_02010_1988_D.pdf fig
    convert fig-000.png -negate -rotate 90 kenebetsu-14a.png
    convert fig-001.png -negate kenebetsu-14b.png

The log panel is 2300 × 1639 and the map 1569 × 1135 px. The three paired details enlarge by 3× using nearest-neighbour sampling. Log crops are 176 × 128 at (0,343), (113,343) and (255,343). Map crops are 140 × 128 at (299,600), (563,654) and (989,594).
