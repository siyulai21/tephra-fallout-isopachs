# Erimo volcanic sand from the Pacific coast of Hokkaido to Tokachi

[All sample and comparison localities](imai.csv) · [Map controls](imai-controls.csv) · [Sources and SHA-256](taiki-provenance.json) · [Phase register](../../inputs/shikotsu-1-phases.csv)

[Imai (1960), pp. 41–44](https://www.jstage.jst.go.jp/article/tga1948/12/2/12_2_41/_pdf) gives a transect of measured sections in Fig. 2. Eleven enclosed beds and one open exposure extend the [Katsui survey](katsui.md). The 472 positions now give 256 measurements, 146 ranges, 63 minima and seven ceilings. Of the 476 sections, 395 have inferred complete local coverage. There are 484 phase readings in all.

## Bed identity and limits

Imai worked in Hidaka in 1957–58 and Tokachi in 1959. Read the labelled 襟裳火山砂 bed in Fig. 2 with the mineral and grain-size comparisons in Table 1 and Fig. 3. The author traces the sorted fall westward into coarser material and compares it to Katsui’s pumice at Bibi. The intervening loams and volcanic units constrain that identification. [Koaze, Nogami and Iwata, p. 177 and Fig. 6](https://doi.org/10.4116/jaqua.12.177) explicitly equate the Erimo volcanic sand with Spfa. Their wedge filling and deformed beds cannot measure original thickness. Neither the early Bibi age near 20 ka nor the later conventional 32,200 radiocarbon years is a date measured at these new columns. Retain the catalogue eruption age.

Use one certain Spfa1_package attribution per correlated column. The printed sections provide no subdivision of that package by eruptive pulse. At eleven sites the sand has material above and below and is the only identified local fall of this event. Treat whole-section coverage there as inferred, subject to erosion and confusion at weathered contacts. At Mukawa the band ends against an irregular open edge. Retain only **at least 164 cm** through the visible portion and a partial section. The [reported survey](../../inputs/shikotsu-1-taiki-reported.csv) carries this bound. The [comparison input](../../inputs/shikotsu-1-taiki-fitting.csv) also records the lower limit beside its numerical substitute.

The ledger includes all 34 Table 1 stations and five lettered sections. A sample grain diameter is never used as a thickness. Of the 19 plotted columns, withhold seven for possible repetition, ambiguous bands or inconsistent numbering. In particular the Rapichi and Kami-Nobuka names in Fig. 2 map to 2 and 17 in Table 1 despite numbers 6 and 16. Retain both label systems in the ledger. Also exclude disturbed cover near Kogoshi. The [1961 terrace study](https://doi.org/10.5190/tga1948.13.57) revisits this landscape and supplies no separately keyed new reading here.

Distance to the nearest pre-review log is a screening measure. The mapped stations are approximate and even different sections on the same terrace can agree in thickness. In sensitivity checks first omit 31 near S180, then 09, 22 and 34, all within 3 km of earlier stations. Test the entire transect as one survey as well. The 1959 and 1960 readings lack a shared outcrop index.

## Checking the figures

Use the original J-STAGE PDF as imai.pdf. Render with Poppler, upper-left pixel origin, no subsequent rescaling. These commands recover the numbered map and both panels with their rulers.

```sh
pdftoppm -f 1 -l 1 -scale-to 5250 -x 1460 -y 1540 -W 1900 -H 1350 -singlefile -png imai.pdf map
pdftoppm -f 2 -l 2 -scale-to 5250 -x 280 -y 375 -W 1920 -H 1400 -singlefile -png imai.pdf upper
pdftoppm -f 2 -l 2 -scale-to 5250 -x 280 -y 1650 -W 1920 -H 1400 -singlefile -png imai.pdf lower
```

Read vertically at LogX. Use the same panel's 600 cm calibration, y = 379 to 1198 above and 335 to 1150 below. With D = BaseY − TopY and H = 819 or 815 px, use floor(600 × (D − 16)/(H + 8)) and ceil(600 × (D + 16)/(H − 8)) in cm. These outer bounds allow eight pixels per bed contact and eight total for the ruler. They measure graphical uncertainty only. Recheck the incline at 09, the faint transitions at 11, 15, 19, 26 and 34, the lower tip of B and the band at C against neighbouring columns. For example at 31 the 307 px band gives 212–241 cm. At B stop at y = 857 and discard the upper estimate.

Fit [MapX, MapY, 1] to [longitude, latitude] by ordinary least squares on all nine controls. K indices count from zero down [the Katsui control file](katsui-controls.csv). mB uses 鵡川駅 and mF1 襟裳岬. Residual RMS is about 2.5 km and the maximum leave-one-out distance 6.4 km. Allow at least 7 km for schematic positions. GSI elevation checks support land positions but cannot locate an exposure.

For PositionSource other than map use the named GSI AddressSearch feature, with the query and response hash in the receipt. 1c.2 and 9b.2 use the third matches for トセップ and 歌別川. Keys 15, 18, 26a, 27, 31 and C use the first results for 浦河町西舎, 新ひだか町三石鳧舞, 比宇川, 日高町厚賀町, 日高町門別本町 and 広尾町音調津. These are locality or river proxies with similar kilometre-scale uncertainty. Decimal places preserve reproducibility.

## Further search

Parallel CiNii Research and J-STAGE searches on 31 December 2026 UTC included 襟裳火山砂, Spfa 北海道, 支笏 軽石 堆積 and 支笏 火山灰 札幌. [Okada (1973), pp. 363–365, Fig. 1 and Table 1](https://doi.org/10.5575/geosoc.79.363) describes the Nitapporo sequence. Sh1i-1 ash 1 cm, Sh1i-2 ash 1–2 cm and Sh1i-3 pumice 300–420 cm would give 302–423 cm if summed. Exclude the underlying sandy loam and Spfa 2. Hold the profile pending a tie to C80-182 (350 cm), S041, S050 or S051. The [Sapporo subsurface](https://doi.org/10.15080/agcjchikyukagaku.75.1_3) and [earlier study](https://doi.org/10.15080/agcjchikyukagaku.71.2_43) yield Spfl without a new separately measured fall. Hokkaido University of Education repository routes for [00003706](https://doi.org/10.32150/00003706) and [00003653](https://doi.org/10.32150/00003653) timed out. Coverage remains open.

## Local visual replay

Keep publisher images local. With imai.csv next to the three PNGs above, this creates a numbered overlay and matching close-ups for every column, including the withheld candidates. Inspect the original Fig. 1 numbers for the remaining grain samples. Colour shows use (green) or deferral (red).

```python
import csv
from PIL import Image, ImageDraw

original = Image.open("map.png").convert("RGB")
layer = original.copy()
pen = ImageDraw.Draw(layer)
for row in csv.DictReader(open("imai.csv", encoding="utf-8")):
    if not row["Figure2"]:
        continue
    tag = "IM60-" + row["Table1"]
    x, y, cx, top, base = [int(row[k]) for k in ("MapX", "MapY", "LogX", "TopY", "BaseY")]
    color = "#007957" if row["Decision"] == "add" else "#af2616"
    pen.ellipse((x-7, y-7, x+7, y+7), outline=color, width=2)
    pen.text((x+8, y-8), tag[5:], fill=color, stroke_fill="white", stroke_width=2)
    original.crop((x-65, y-65, x+65, y+65)).resize((520, 520)).save(tag+"-map.png")
    column = Image.open(row["Panel"]+".png")
    column.crop((cx-65, max(0,top-70), cx+65, min(column.height,base+70))).save(tag+"-log.png")
layer.save("IM60-overlay.png")
```
