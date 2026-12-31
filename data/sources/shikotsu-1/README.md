# Sources for Shikotsu-1 fallout

[Imai’s Erimo volcanic sand columns](../../audits/shikotsu-1/imai.md) · [Field register](../../audits/shikotsu-1/imai.csv) · [Input receipt](../../audits/shikotsu-1/taiki-provenance.json)

[Katsui’s Spfa 1 field stations](../../audits/shikotsu-1/katsui.md) · [Field register](../../audits/shikotsu-1/katsui.csv) · [Input receipt](../../audits/shikotsu-1/taiki-provenance.json)

Takarada et al. published the 228-feature Spfa-1 thickness layer with the 2022 *Distribution Map of Shikotsu Ignimbrite and Associated Deposits*. The local ZIP preserves the original SHP, SHX, DBF, PRJ and encoding members. The manifest identifies the complete upstream distribution and the bytes of each selected member. The GIS legend identifies JGD2000, centimetres and the suffix used for estimated thickness. [GSJ releases](https://www.gsj.jp/Map/JP/lvi.html) · [Release and member hashes](upstream.json) · [Original point layer](fall-points.zip) · [GIS legend](https://www.gsj.jp/data/LVI/02/GSJ_MAP_LVI_02_2022_V01.zip)

The field crosswalk records outcrop coordinates and descriptions in the GSJ map appendix, the five sampling rows in Yamamoto’s Table 3.2 and Nakagawa et al.’s field-guide stops. The 1996 outcrop catalogue gives the Bibi and Shuen site descriptions. [GSJ map and photographed sections](https://gbank.gsj.jp/volcano/lvi/shikotsu/) · [Open-File 632](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf) · [Field guide](https://doi.org/10.5575/geosoc.2018.0038) · [Opoppu stratigraphy](https://doi.org/10.5026/jgeography.127.247) · [Bibi and Shuen](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_en.html)

Aoki et al., Nagahashi et al. and Aoike et al. give Pacific, lake and Chikyu horizon thicknesses and positions. Nakamura et al. provide the six Spfa-1 horizon descriptions for four MD179 cores. Three sites have published navigation coordinates. The fourth, MD179-3299, is located on the cruise map after a search of the MD179 lithological reports, station papers and the French and Japanese cruise catalogues for exact coordinates. The map supplies only that position. The unmarked image is panel B cropped at (570, 180) to (1060, 810) on page 2 of Kakuwa et al., rendered at 2,400 pixels on the long side. [Mirai cruise and station tables](https://dl.ndl.go.jp/pid/8792211) · [JAMSTEC cruise register](https://doi.org/10.17596/0001906) · [Nagahashi et al.](https://doi.org/10.4116/jaqua.57.65) · [Chikyu station register and T11 depth intervals](https://www.palaeo-soc-japan.jp/publications/87%20Aoike%20et%20al.pdf) · [Nakamura et al., Table 1](https://doi.org/10.3720/japt.78.79) · [MD179 cruise layout](https://doi.org/10.3720/japt.78.97) · [3296 and 3301 navigation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4912158/) · [3304 navigation](https://www.sciencedirect.com/science/article/pii/S1367912013006494)

The paper is linked because permission to redistribute the PDF is unconfirmed. For local replay use an authorized copy at `figures/kakuwa2013.pdf` with SHA-256 `6a09f361a1ec0b9e69ffa40b3d891aa46b1541dedb984b07126f114cd7d16558`. Render the unrotated 1,697 × 2,400 pixel page, then take the original panel without resampling. Pixel coordinates and graticule selections refer to the 490 × 630 pixel crop, with x rightward and y downward. [Kakuwa et al., Fig. 1B, PDF p. 2](https://doi.org/10.3720/japt.78.97) · [Plate renderer](../../../benchmarks/japanese_caldera_maps.py)

```sh
pdftoppm -f 2 -l 2 -scale-to 2400 -png -singlefile figures/kakuwa2013.pdf /tmp/kakuwa-page
python -c "from PIL import Image; Image.open('/tmp/kakuwa-page.png').crop((570, 180, 1060, 810)).save('kakuwa-fig1b.png')"
```

[Field-record decisions](field-records.csv) · [Figure pixels](kakuwa-fig1b.png) · [Axis control coordinates](md179-controls.csv) · [Station cross-checks](md179-position.csv) · [Numbered cruise map and close-ups](../../audits/shikotsu-1/figures/README.md) · [Reconciled audit](../../audits/shikotsu-1/README.md)

## Second review

All pixel coordinates use the upper-left corner of the retained source crop. The pixel and control CSVs retain the original axes and station labels. Source PDFs can be recovered from the following records.

| Source | PDF SHA-256 | Source rendering and field |
|---|---|---|
| [Yamagata (2000)](https://juen.repo.nii.ac.jp/records/4757) | c888dcad260aa5e258764e9fa9e5ea190caa54473f39f7966315533399acc809 | Figure 4, printed p. 448. Render PDF p. 4 at 1,850 px on the long edge and crop (144, 882, 1110, 1570). Individual symbols provide thickness and location. |
| [Oka et al. (2023)](https://hrcg.jp/general_geology/archive/071/03_Oka2023_H.pdf) | a1c7391010d7be4312971f7dece3cf424e31456cffd344de1c4bd79cad07592d | Full issue PDF p. 33, printed p. 31, Figure 3. Render at 1,750 px and crop (160, 112, 1060, 752). The green L1 triangle gives the location. Logs supply thickness. |
| [Kimura et al. (2014), GSJ OFR 590](https://www.gsj.jp/publications/pub/openfile/openfile0590.html) | cb19e0e1125fd23258a34c54e7e38f698c661819d22ddbaaef565bdc1c61f5aa | Report body Figure 1, printed p. 8. The field map checks the printed DMS. The 920 × 1,300 px original page was cropped at (229, 245, 721, 981). The core point is (237, 443) in this crop. |
| [HEPCO Tomari survey](https://www.hepco.co.jp/energy/atomic/safety_improve/info/pdf/examination_meeting_1228_8.pdf) | 785be88ef953951b10630fb7f983ea46c332b1b8d29272008966c5c1ede75416 | Operator PDF p. 28, printed p. 268. Render at 1,500 px and crop (895, 275, 1490, 965). Only the core positions come from the chart. |

Yamagata’s register uses 53 sea-coast and 13 lake-shore vertices, two capes and Lake Shikotsu. The GSHHG high-resolution sea and lake outlines were sampled at at most 0.0008° intervals in tiles h/31/13 and h/32/13, then projected to UTM 54N. Starting from a three-landmark affine fit, robust least squares matched the drawn shoreline vertices to the nearest projected shoreline. The archived correspondences replay the fitted transform with a 0.35 km soft-L1 scale and twice the weight on the three named landmarks. The independent Bibi station has zero fitting weight in the registration. [Registration controls](yamagata-controls.csv) · [All 129 marker readings](yamagata-pixels.csv) · [Numbered figure and detailed crops](../../audits/shikotsu-1/figures/yamagata.md) · [Seven reviewed readings, native scan and screenshot registration](../../audits/shikotsu-1/yamagata-review.md)

For the Minami-Naganuma road check, assemble the nine GSI standard 256 px tiles at zoom 14, x = 14640–14642 and y = 6021–6023, in increasing x and y. Crop (136, 245, 573, 659) from the resulting north-up mosaic. The historical road geometry and corrected DMS agree near the point (212, 229) in this crop. [Official reference tile](https://cyberjapandata.gsi.go.jp/xyz/std/14/14641/6022.png) · [Saved road comparison](kimura-gsi.png) · [Field interpretation](../../audits/shikotsu-1/second-review.md)

## Excavation registers and measured columns

Nakagawa et al.'s field-guide text supplies the positions for Stops 4 and 5. The missing thickness fields are in their keyed stratigraphic columns, Figures 14–15 (PDF pp. 12, 14, printed pp. 484, 486). Render each page at 1,350 pixels on the long side, crop from (60, 100) with width 155 and height 690, and read from the upper left. The annotated bed heights are 184 and 141 pixels with 59 pixels per metre in both independent bars. Add a pixel to the bed span, subtract one pixel from the bar span and round up to the next 10 cm. This gives conditional ceilings of 320 and 250 cm. The original guide PDF SHA-256 is `0262966f9860330d4ade6ed8870adec38b2ab2df9a0a16b817103a6209704acc`. [Original guide](https://doi.org/10.5575/geosoc.2018.0038) · [Stop 4 column](guide-fig14.png) · [Stop 5 column](guide-fig15.png) · [Contact and scale pixels](guide-scaled-sections.csv)

The Hamaatsuma 3, Koinuma 2 and Kagawa excavation reports supply independent archaeological registrations and distinguish primary layers, disturbed beds and local thickness variation. The Chitose, Obihiro and Nukanai sheets document terrace facies farther from the vent. The ledger specifies the evidence behind substitutions, geographic proxies, reach-level minima and the remaining occurrence-only decisions. [Hamaatsuma 3](https://sitereports.nabunken.go.jp/28579) · [Koinuma 2](https://sitereports.nabunken.go.jp/70362) · [Kagawa](https://sitereports.nabunken.go.jp/25678) · [Detailed interpretation](../../audits/shikotsu-1/distal-review.md)

## Chitose survey

Soya & Satoh (1980), 5万分の1地質図幅「千歳」(曽屋龍典・佐藤博之, 産総研地質調査総合センター), [Fig. 8, pp. 20–21](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_04042_1980_D.pdf#page=27), give centimetre labels and a location inset. The tephra-fallout-isopachs contributors rendered and cropped the figure, annotated the inset and interpreted the readings under the [GSJ web-use terms](https://www.gsj.jp/license/license.html). The [source extracts](chitose/), [13 numbered logs](chitose/chitose-stations.csv), [GSI alignment controls](chitose/chitose-controls.csv) and [review and replay instructions](../../audits/shikotsu-1/chitose.md) document the additions and exclusions.

## Taishō terrace logs

[Field evidence, extraction and replay](../../audits/shikotsu-1/taisho.md) · [Station ledger](../../audits/shikotsu-1/taisho.csv) · [Checksums](../../audits/shikotsu-1/terraces-provenance.json)

Source for the [key and six column panels](taisho/) is 5万分の1地質図幅「大正」, 小坂利幸ほか (1979), 産総研地質調査総合センター, [Figs. 8–12](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02052_1979_D.pdf#page=22). The tephra-fallout-isopachs contributors extracted the original stencils and restored their page polarity under the [GSJ web terms](https://www.gsj.jp/license/license.html). The numerical interpretations are ours.

## Obihiro field columns

Source for the [key](obihiro/fig17.png) and figures [18](obihiro/fig18.png), [19](obihiro/fig19.png), [21](obihiro/fig21.png) and [22](obihiro/fig22.png) is [5万分の1地質図幅「帯広」](https://www.gsj.jp/Map/JP/docs/5man_doc/02/02_042.htm), 松沢逸巳・松井愈・近堂祐弘・瀬川秀良・田中実・小久保公司 (1981), 地質調査所, now 産総研地質調査総合センター (GSJ, AIST). The tephra-fallout-isopachs contributors extracted the survey’s own field columns from the [GSJ report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02042_1981_D.pdf#page=40), restored ink polarity and rotated Fig. 21 upright. The annotated copies, contact interpretations and coordinate calculations are by the contributors. [GSJ web terms, §1](https://www.gsj.jp/license/license.html) · [Hokkaido map series](https://www.gsj.jp/license/index.html)

The [station sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02042_1981_200dpi.jpg) remains at GSJ. No underlying topographic image is included. [Audit and replay](../../audits/shikotsu-1/obihiro.md) · [36 columns](../../audits/shikotsu-1/obihiro.csv) · [Source checksums](../../audits/shikotsu-1/obihiro-provenance.json)

## Chūrui field key

Yamaguchi, S., Satoh, H. and Matsui, M. (2003), 忠類地域の地質, Geological Survey of Japan, AIST (産総研地質調査総合センター), sheet 02059. The contributors extracted [Fig. 23](churui/fig23.png) from [p. 38 of the report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02059_2003_D.pdf#page=45) and restored ink polarity. The [station map, readings and interpretations](../../audits/shikotsu-1/churui.md) are by the contributors. The base map and panels crediting third-party logs remain at GSJ. [Web terms §1](https://www.gsj.jp/license/license.html) · [Map terms](https://www.gsj.jp/license/index.html)

## Nukanai and Tokachi-Ikeda field columns

Geological Survey of Japan, AIST (産総研地質調査総合センター). Yamaguchi, S. & Satoh, H. (1989), [糠内地域の地質](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02053_1989_D.pdf#page=57), figures 29–31, 33, 34 and 36. Matsui, M. & Yamaguchi, S. (2000), [十勝池田地域の地質](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02043_2000_D.pdf#page=48), figures 26–28. The contributors extracted the [column panels](tokachi/), restored their ink polarity and made the [station plot and thickness interpretations](../../audits/shikotsu-1/tokachi.md). Underlying topographic maps remain at GSJ. [GSJ terms §1](https://www.gsj.jp/license/license.html) · [Map terms](https://www.gsj.jp/license/index.html)

## Kamisatsunai

Matsushita, K., Kosaka, T., Kontani, Y. & Miyasaka, S. (1979). *Kamisatsunai* (上札内), 1:50,000, Kushiro 58, Geological Survey of Hokkaido. [HRO explanatory text](https://www.hro.or.jp/upload/29685/kushiro58.pdf) · [GSJ copy of the GSH sheet](https://www.gsj.jp/data/50KGM/JPG/GSH_MAP_G050_02058_1979_200dpi.jpg). Accessed 28 December 2026 UTC. The [audit](../../audits/shikotsu-1/kamisatsunai.md) records original readings from Figs. 7–12 and the field symbols. Retain only the factual ledger, independent plot and instructions for local overlays. Redistribution rights for these Hokkaido scans have not been established.

## Taiki

Matsui, M., Satoh, H., Kosaka, T., Miyasaka, S., Sasajima, S., Akiba, C., Migiya, M. & Kasugai, A. (1974). [大樹地域の地質, Geology of the Taiki district](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02064_1974_D.pdf), Kushiro 64. Geological Survey of Japan, now GSJ, AIST (産総研地質調査総合センター). The contributors extracted the [original column drawings and station diagram](taiki/), restored the ink polarity and rotated Figs. 23 and 26 upright. The [numbered overlays, control plot and readings](../../audits/shikotsu-1/taiki.md) are by the contributors. [GSJ terms §1](https://www.gsj.jp/license/license.html) · [Sheet terms](https://www.gsj.jp/license/index.html)

Read [Kimura et al. (1972), p. 168](https://doi.org/10.4116/jaqua.11.161) with the [sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02064_1974_200dpi.jpg) for the Me-01 dune. Akiba, C., Kizaki, K., Miyasaka, S. & Kontani, Y. (1975), [上豊似, Kamitoyoni, Kushiro 63](https://www.hro.or.jp/upload/29691/kushiro63.pdf#page=27), Geological Survey of Hokkaido, Fig. 12 supplies three other printed thicknesses. Accessed 28 December 2026 UTC. The dune figures, underlying topography and Hokkaido plates remain at the linked archives.
