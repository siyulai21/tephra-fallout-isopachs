# Shikotsu pumice on the Nukanai and Tokachi-Ikeda sheets

**17 of 46 columns supply new Spfa-1 observations** east of the caldera. Fifteen are ranges, one is a stated thickness and one is a minimum. Each enters the [399-site survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/shikotsu-1-tokachi-reported.csv) once. The [phase register](../../inputs/shikotsu-1-phases.csv) retains one Spfa1_package row per new section. The named bed has a certain correlation, even where its internal phases cannot be separated.

[Station and contact ledger](tokachi.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/shikotsu-1-tokachi-fitting.csv) · [Checksums](tokachi-provenance.json) · [Source credits](../../sources/shikotsu-1/README.md) · [Previous survey](churui.md)

![All 46 numbered columns on the two Tokachi sheets. Filled circles show the 17 readings and open triangles the 29 withheld columns.](figures/tokachi-locations.png)

## Source and site checks

On 28 December 2026 UTC we checked the GSJ 1:50,000 reports, plates, printed locality numbers, tables and text for 支笏, 降下軽石, 層厚, 二次堆積物 and 古砂丘. The authors give thicknesses for individual exposures in the text. We found no table of coordinates and thicknesses covering the two series. We used their station marks for location and scaled only the named beds lacking a reported value.

* **NU89** covers [糠内地域の地質, Yamaguchi & Satoh (1989), pp. 51–62](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02053_1989_D.pdf#page=57) and the [Nukanai sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02053_1989_200dpi.jpg). The p. 57 description at 19 gives **45 cm**. The drawing would imply 50 cm. At 13 the correlation line joins the Spfa-1 beds at 12 and 14. At 11, 16 and 17 exclude the gravel. Withhold 02 because the basal contact is uncertain and 15 because p. 55 identifies secondary material. The other nine withheld logs lack a securely bounded primary bed. Do not include dune sand, ball loam, Spfa-2, Op-1, Ssfa or older units.
* **TI00** covers [十勝池田地域の地質, Matsui & Yamaguchi (2000), pp. 43–51](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02043_2000_D.pdf#page=48) and the [Tokachi-Ikeda sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02043_2000_200dpi.jpg). Page 46 identifies only the upper **20 cm of 45 cm** at Route 38, column 12. Carry 20 cm as a minimum with partial section coverage. Leave the remaining 25 cm unassigned. At 06 separate En-a and the intervening sediment. East of the Toshibetsu only 14 among 13–16 supplies the named bed. Neither periglacial disturbance nor regional thickness descriptions on p. 51 give another point measurement.
* At the other 16 accepted sites the local log shows a top and base for the identified primary package, with no other local primary unit of this eruption indicated. This supports complete local coverage without assuming all eruptive phases reached the section. Later disturbance and basal mixing can still affect preserved thickness. [Nakashihoro, p. 36](https://www.hro.or.jp/upload/29661/kushiro30.pdf#page=38) includes weathered or redeposited material within loam. [Takashima](https://www.hro.or.jp/upload/29663/kushiro31.pdf) yielded no additional secure tie.

## Recheck the contacts

The table links the survey columns. Page numbers refer to print, with PDF leaves in parentheses. Use `pdfimages -png` on leaves 57–65 and 48–53 respectively, taking each series from file 000 and restoring dark ink on white. Site numbers restart on the second sheet.

| Sheet and stations | Figure | Page | File suffix | Pixels per metre |
|---|---|---|---|---|
| NU89 01–04 | [29](../../sources/shikotsu-1/tokachi/nu89-fig29.png) | 51 (57) | 000 | 395 |
| NU89 05–07 | [30](../../sources/shikotsu-1/tokachi/nu89-fig30.png) | 52 (58) | 001 | 395 |
| NU89 08–11 | [31](../../sources/shikotsu-1/tokachi/nu89-fig31.png) | 53 (59) | 002 | 396 |
| NU89 12–15 | [33 and 34](../../sources/shikotsu-1/tokachi/nu89-fig33-34.png) | 55 (61) | 005 | 395 |
| NU89 16–19 | [36](../../sources/shikotsu-1/tokachi/nu89-fig36.png) | 58 (64) | 008 | 396 |
| NU89 20–24 | [37](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02053_1989_D.pdf#page=65) | 59 (65) | 009 | withheld |
| TI00 01–04 | [26](../../sources/shikotsu-1/tokachi/ti00-fig26.png) | 43 (48) | 000 | 354 |
| TI00 05–11 | [27](../../sources/shikotsu-1/tokachi/ti00-fig27.png) | 44 (49) | 001 | 354 |
| TI00 12–16 | [28](../../sources/shikotsu-1/tokachi/ti00-fig28.png) | 47 (52) | 002 | 356 |
| TI00 17–22 | [29](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02043_2000_D.pdf#page=53) | 48 (53) | 003 | withheld |

Read zero-based pixels from the upper left. At LogX, take the span *s* = BaseY − TopY against the local ruler *h*. Allow three pixels per contact and four pixels per metre for the scale. Round 100(*s* − 6)/(*h* + 4) down and 100(*s* + 6)/(*h* − 4) up to whole centimetres. Thus 57 pixels at NU89-04 give 12–17 cm. RecheckY records the mean row of highest ink count (greyscale below 128) over 57 pixels centred on LogX within seven rows of each contact. The second picks fall within the contact allowance. They check line placement only.

## Locate the field marks

Use the original 200 dpi GSJ sheets. Both span 143°15′–30′ E. Nukanai runs from 42°50′ to 42°40′ N, Tokachi-Ikeda from 43°00′ to 42°50′ N. These are pre-transition Japanese sheets. We assume Tokyo datum, then transform EPSG:4301 to EPSG:4326 with longitude first.

| Sheet | NW | NE | SW | SE | Independent tick offsets in pixels |
|---|---|---|---|---|---|
| NU89 | 1761,290 | 4976,288 | 1753,3204 | 4975,3203 | +1, +1, −2, −2, 0, 0 |
| TI00 | 1648,305 | 4856,309 | 1632,3218 | 4849,3221 | 0, 0, 0, −1, −1, 0 |

Solve for east fraction *u* and south fraction *v* by bilinear interpolation of the four corners to MapX, MapY. Check the 20′ and 25′ ticks on north and south edges, then the middle tick on west and east edges, positive right or down. Six checks per sheet differ by at most two pixels (about 13 m). NU89-04 at (2286,2332) gives (0.164789,0.700828), then (143.291197,42.716529) in Tokyo datum and (143.28730,42.71906) WGS84. TI00-02 at (2326,2672) gives (0.214908,0.812329), then (143.303727,42.864612) and (143.29982,42.86712).

Allow roughly 150 m for symbol choice, printing and approximate locality, more if the datum assumption fails (about 0.4 km shift). The nearest prior entry is Y00-105, 364 m from NU89-12. The two surveys give 7 cm and 22–27 cm with no common station identity. Retain separate observations and test omission. NU89-16 and withheld NU89-20 are nearby, distinct numbers. No contours or noncoincident phase sums enter the data.

To view all numbered overlays and close-ups locally, save the two linked JPEGs as `NU89.jpg` and `TI00.jpg` next to the ledger and run this code. The base mapping remains at GSJ.

```python
import csv
from PIL import Image, ImageDraw

with open("tokachi.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for prefix in ("NU89", "TI00"):
    sheet = Image.open(prefix + ".jpg").convert("RGB")
    marked = sheet.copy()
    pen = ImageDraw.Draw(marked)
    for row in rows:
        name = row["Candidate"]
        if name.startswith(prefix):
            x, y = int(row["MapX"]), int(row["MapY"])
            color = "navy" if row["Decision"] == "accept" else "darkorange"
            pen.ellipse((x-13, y-13, x+13, y+13), outline=color, width=3)
            pen.text((x+16, y-16), name[-2:], fill=color, stroke_width=2, stroke_fill="white")
            sheet.crop((x-100, y-70, x+100, y+70)).save(name + ".png")
    marked.save(prefix + "-marked.png")
```

## Sensitivity

With the same accelerated survey fit on a 1,440 × 385 grid, the volume changes from 281.54 to 283.83 km³. Omitting NU89-12 gives 283.89, omitting Y00-104 through 106 gives 283.30 and dropping the Route 38 minimum gives 283.91. Omitting 19 or 17 gives 284.01 or 283.28. Widening all 15 intervals by 2 cm at both ends gives 283.75. All retain the 0.420 cm tail anchor. These are survey diagnostics. The [published whole-section calculation](../../../eruptions/shikotsu-1/README.md) uses the section constraints and gives 278.02 km³.
