# Southern Hōei exposures

These [map positions, scales, profile measurements and source fingerprints](controls.json) and [chemistry readings](chemistry.csv) support the [trench and outcrop comparison](../../../audits/fuji-hoei-revision/southern-trenches/README.md). The article files remain with their publishers. The project records observations and interpretive decisions.

## Original records and conventions

| Key | Publication and locator | Use |
|---|---|---|
| TK07 | Takada and Kobayashi (2007), [Bulletin of the Geological Survey of Japan 57, 329–356](https://doi.org/10.9795/bullgsj.57.329). [GSJ copy](https://www.gsj.jp/data/bulletin/57_11_02.pdf), pp. 330, 334, 341–342, 347–349. | Figures 1 and 3, 11, 17 and 18. The [existing twenty cards](../../fuji-holocene/section-review/README.md) identify the columns. |
| JA96 | Miyaji (1996), CB-18, p. 242, [Inventory of Quaternary Outcrops, Tephras in Japan](https://quaternary.jp/books/Inventory_of_Quaternary_Outcrops_-Tephras_in_Japan-_JAQUA.pdf#page=259), NCID BA30551109. | July 1995 description, plotted section, coordinates and scale bars. |
| KA14 | Kaneko et al. (2014), [Bulletin of the Volcanological Society of Japan 59, 41–54](https://doi.org/10.18940/kazan.59.2_41), pp. 43, 45, 47 and 53–54. | Tarōbō strata in Fig. 2c, §3, Table 1 and footnotes, Appendix. |
| YA16 | Yamamoto et al. (2016), [Journal of the Geological Society of Japan 122, 433–444](https://doi.org/10.5575/geosoc.2016.0036). | Stop 2 coordinates and description of recent burial. The nearby discussion of different pumices belongs to Stop 1. |

Image identifiers use the one-based PDF page followed by the zero-based image ordinal on that page. The remaining fields give width, height, encoding check and SHA-256. JPEG identifiers refer to the compressed stream or to the corresponding archived file from [GSJ / AIST](../../fuji-holocene/README.md). For the one-bit chemistry image use the decoded pixels in row-major order, black = 0, white = 255. Native coordinates start at the centre of the first pixel, right and down positive. **Only the TK07 Fig. 1 map is rotated**. With original image coordinates `u, v` use `x = 1316 − v`, `y = u`.

The profile readings specify the station, image, x, upper y and lower y. Each depth scale gives two ordinates and the intervening depth in metres. JA96 uses the vertical 10 m scale at the right to compute thickness. Its separate 20 m bar measures horizontal positions. KA14 depth labels have no individual tick lines. Use the centres of the printed 0 and 20 numerals, checking the 5, 10 and 15 numerals at about rows 222, 408 and 593. The different legends and scales require separate interpretation.

The chemistry records preserve all 22 rows and the order of the 10 major oxides in KA14 Table 1. `FeO_star` retains the column headed FeO*. The last two numbers in each row are the reported total and normalized SiO₂. Footnote 5 reports 0.11% SO₃ separately. Two independent transcriptions agreed on all 264 numbers. To reproduce the check against the second transcript take the first word of each sample name, then its 12 printed numeric strings, separated by single spaces, one LF-terminated row per sample. The SHA-256 is `486da374d55c4e3ed94ba0919adb1e983afd7ce7d92291069f8a643bcee36c61`.

## Search and remaining uncertainties

On 2026-12-14 we searched CiNii Research and J-STAGE by location, unit, trench and author, including combinations of 富士山, 富士火山, 赤塚, 赤塚スコリア, 印野丸尾, 須山胎内, 御胎内, 宝永, 宝永スコリア, 幕岩, 太郎坊, 上の赤塚, トレンチ, 宮地, FJ208, Akatsuka and Tarobo. The [GSJ profile inventory](../../../audits/fuji-hoei-revision/gsj-review/README.md) covers the workbook evidence. Other rows checked include GS-FJ-21, -22 and -23 in [OFR 702 Table 1](../../fuji-holocene/gsj_openfile_702_1.xlsx), localities 184–186. These records concern other beds. Their positions alone cannot supply a 1707 reading.

The full field notebooks for KML 84, 87 and 57 have not been recovered. Miyaji et al. (1992), *Tephrochronological History of Mt. Fuji*, 29th IGC Field Trip Guide Book 4, pp. 75–109, Stop 2-5, and the 2003 Uesugi account cited by TK07 and KA14 are leads for the earlier Tarōbō exposures. A direct tie to individual walls or field codes could change the correspondence decisions. Preserve contradictory values and profiles until those links are established.

[Derivation](../../../../benchmarks/pacific_hoei_southern.py) · [Replay and checks](../../../audits/fuji-hoei-revision/southern-trenches/README.md#replay)
