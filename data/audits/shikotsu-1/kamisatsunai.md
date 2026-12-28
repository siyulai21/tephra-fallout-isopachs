# Shikotsu pumice on the Kamisatsunai sheet

**17 new sections** in southern Tokachi bring the survey to [416 sites](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/shikotsu-1-kamisatsunai-reported.csv). The [ledger](kamisatsunai.csv) records all 36 columns checked, including 19 held out. [Fitting data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/shikotsu-1-kamisatsunai-fitting.csv) · [Phase evidence](../../inputs/shikotsu-1-phases.csv) · [Checksums](kamisatsunai-provenance.json) · [Previous edition](tokachi.md)

![Kamisatsunai field numbers, positions, 16 scaled intervals and one stated measurement](figures/kamisatsunai-locations.png)

## Reading the field columns

Matsushita, K., Kosaka, T., Kontani, Y. & Miyasaka, S. (1979). *Kamisatsunai* (上札内), Geological Survey of Hokkaido, 1:50,000, Kushiro 58. Use the [explanatory text](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=33) for the stratigraphy and the [geological sheet](https://www.gsj.jp/data/50KGM/JPG/GSH_MAP_G050_02058_1979_200dpi.jpg) for the circled red field numbers. A search of the HRO report, including the sections on 支笏, 降下軽石, 古砂丘 and 二次堆積物, its tables and bibliography, and the GSJ sheet record found no table pairing the outcrop positions and contact measurements. The scans remain with their hosts. The receipt gives both file hashes.

| Figure | Printed location | Columns | Retained field numbers |
|---|---|---:|---|
| [7](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=37) | p. 31 | 8 | 31, 30 |
| [8](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=38) | p. 32 | 9 | 12, 27, 26, 40 |
| [9](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=39) | Insert after p. 32 | 3 | 11 |
| 10 | Same insert | 6 | 24, 13, 14, 21, 9, 8 |
| 11 | Same insert | 4 | None |
| [12](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=46) | Insert after p. 38 | 6 | 17, 19, 7, 44 |

Trace the named Spfa-1 (支笏降下軽石) between the breaks in each log. The ledger identifies the bounding units or reason to stop at each section. Leave out loam, Spfa-2 and other named falls, including En-a, Op and Hpfa. At Yamato use the [65 cm reported for 19 on p. 37](https://www.hro.or.jp/upload/29685/kushiro58.pdf#page=44). Its drawn span independently gives 65.3 cm. The adjacent sand body at 20, over 3 m thick, is wind-reworked pumice (古砂丘). Figure 13 provides no additional primary thickness. The deep wells and younger deposits in Figs. 5 and 14–15 give no additional matched sections here.

Each retained log shows a locally bounded primary bed with no identified missing part of the local fall. Record one complete section with certain attribution to `Spfa1_package`, scoped to that package. This says nothing about how many eruptive pulses reached the locality. Neither the loam beneath the bed nor an absent older unit supplies another thickness. Use `range` for the 16 graphical readings. Keep the reported 65 cm once.

At 32, two labels and a mixed lower interval prevent isolating a primary thickness. At 28 the basal break is indistinct. At 2, 5, 36 and 37 the printed symbols do not permit secure individual station ties. The other twelve held logs lack a secure primary Spfa-1 label. None supplies a zero or a limit.

## Reading error and position

The ledger uses zero-based pixels from the upper left of the native images. Extract the embedded images with `pdfimages -f 33 -l 46 -png kushiro58.pdf nu`. For Figs. 7, 8, 9, 10 and 12 respectively the 0–2 m rulers run from y 613–1239 at x 479, 2183–2807 at 680, 671–1297 at 698, 681–1306 at 1740 and 680–1305 at 510. Divide each span by two to obtain pixels per metre *h*. For contact separation *s* allow three pixels on either contact and four pixels per metre in scale. Round `100(s−6)/(h+4)` down and `100(s+6)/(h−4)` up to centimetres. These limits cover the graphical reading, without an allowance for post-depositional compaction. As an ink check, count pixels below greyscale 128 over `LogX ± 28` within seven rows of each contact. The mean position of the darkest tied rows agrees to within half a pixel. This checks the drawn line only.

On the 5,741 × 3,988 sheet use the northwest, northeast, southwest and southeast graticule corners (1650,352), (4866,353), (1638,3245), (4863,3249). Invert their bilinear interpolation for fractional easting *u* and southing *v*. Transform (143 + *u*/4, 42 + 2/3 − *v*/6) from Tokyo to WGS 84 (EPSG 4301 to 4326, longitude first). Independent ticks at 143°05′ and 143°10′ give x 2725 and 3793 north, 2714 and 3787 south. The 42°35′ ticks give y 1799 west and 1801 east. Residuals of up to three pixels correspond to about 19 m. Allow about 150 m for station symbols and registration. The five decimal places preserve the calculation.

The nearest prior location, TS79-33, lies 308 m from 44 across the Taishō sheet edge. It records 25–31 cm versus 43–49 cm on a different substrate. Moto-Sarabetsu 30 and 31 are respectively 511 and 694 m from the 85 cm Y00-111. The logs and field numbers give no shared section. Keep each observation separate, including nearby 11 and 12 and the contrasting Nakano River pair 8 and 9. No isopach enters the calculation.

## Reproduce the overlays

Save the linked sheet as `hi.jpg` beside the ledger and the extracted images. This produces the full marked map, marked column sheets, station crops and contact details for local review. Blue marks identify accepted sites and orange marks flag withheld positions where a candidate symbol was recorded.

```python
import csv
from PIL import Image, ImageDraw

sheet = Image.open("hi.jpg").convert("RGB")
marked = sheet.copy()
pages = {n: Image.open(f"nu-{n:03}.png").convert("RGB") for n in (4, 5, 6, 13)}
proofs = {n: page.copy() for n, page in pages.items()}
with open("kamisatsunai.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        name = row["Candidate"]
        if row["MapX"]:
            x, y = int(row["MapX"]), int(row["MapY"])
            ink = "navy" if row["Decision"] == "accept" else "darkorange"
            pen = ImageDraw.Draw(marked)
            pen.ellipse((x-13, y-13, x+13, y+13), outline=ink, width=2)
            pen.text((x+15, y-8), name[-2:], ink, stroke_width=2, stroke_fill="white")
            sheet.crop((x-100, y-80, x+100, y+80)).save(name + "-station.png")
        if not row["LogX"]:
            continue
        n = {37: 4, 38: 5, 39: 6, 46: 13}[int(row["Leaf"])]
        x, t, b = (int(row[k]) for k in ("LogX", "TopY", "BaseY"))
        pen = ImageDraw.Draw(proofs[n])
        pen.text((x-72, t-20), name[-2:], "navy")
        for y in (t, b):
            pen.line((x-75, y, x-31, y), fill="navy", width=3)
        proofs[n].crop((x-90, t-110, x+90, b+110)).save(name + "-bed.png")
marked.save("KS79-marked.png")
for n, page in proofs.items():
    page.save(f"nu-{n:03}-marked.png")
```

## Influence on the reconstruction

At 1,440 angles and 385 radial nodes the accelerated survey volume falls from 283.83 to 282.67 km³ with the same 0.420 cm tail anchor. Omitting 44 gives 282.69, omitting 30 and 31 gives 282.90, and omitting 11 and 12 gives 282.85. Dropping the thin 31 alone gives 282.91 and dropping the thick 9 gives 282.68. Widening each graphical range by 2 cm at both ends gives 282.67. The [published case](../../../eruptions/shikotsu-1/README.md) reports the full survey, the principal whole-section estimate and the separate joint reconstruction.
