# Shikotsu pumice on the Chūrui sheet

**27 additional sections 159–179 km from Shikotsu** bring the [survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/shikotsu-1-churui-reported.csv) to 382 sites. One roadcut has a stated thickness. The other 26 sections give ranges from scaled logs. The [42-column ledger](churui.csv) pairs each log with its numbered field mark, contact readings, nearest previous record and decision.

[Fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/shikotsu-1-churui-fitting.csv) · [Phase evidence](../../inputs/shikotsu-1-phases.csv) · [Checksums](churui-provenance.json) · [Source credit](../../sources/shikotsu-1/README.md) · [Previous audit](obihiro.md)

## Reading the survey

Yamaguchi, S., Satoh, H. and Matsui, M. (2003), [忠類地域の地質, Geology of the Chūrui district](https://www.gsj.jp/Map/JP/docs/5man_doc/02/02_059.htm), Geological Survey of Japan, AIST, sheet 02059, 68 pp. Use the [report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02059_2003_D.pdf#page=45) and [1:50,000 sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02059_2003_200dpi.jpg). The 1972–76 survey also credits 十勝団体研究会編 (1978), 十勝平野, 地団研専報 22, 433 pp. The ※ marks identify inherited logs 6, 8–11, 14–16, 18–19, 22–23, 25–26, 28–31, 35, 40 and 41. Count each once.

![Chūrui locations keyed to the field numbers, with 15 withheld columns marked in orange](figures/churui-locations.png)

Use only the named Spfa-1 bed or its direct trace between enclosing lithologies. The [Fig. 23 key and logs](../../sources/shikotsu-1/churui/fig23.png) distinguish it from En-a, Ta-b, Kt beds and older Shikotsu falls. At 1 the text on p. 37 reports 15 cm at about 70 cm depth over 12 cm of pale clay. Its 56 pixels independently give 15.0 cm. At 30 the 221 pixels give about 76 cm, consistent with p. 51. Leave the underlying Spfa-7 to 10 and Kt-6 out. Use the local column at 34 despite lateral variation. At 36 allow twice the normal reading error for the diffuse upper edge.

For these 27 logs the named package is bounded above and below and the adjacent beds show no further local primary unit of this event. Infer a complete **local** section with one certain `Spfa1_package` row of scope `phase_subset`. The logs cannot resolve the internal units or prove that every eruptive phase reached the site. Each section enters the single-field survey once. The combined inventory has 236 measurements, 57 reported minima, 83 ranges and six ceilings. The 393 phase rows cover 318 complete and 67 partial sections.

Exclude the explicitly wind-worked sand at 12, the questioned ties at 15 and 17, and twelve columns lacking a distinct named interval. Fig. 39 shows dunes. Fig. 40 (43–51) supplies no defensible primary bed, including secondary material at 46. Neither a dune height nor an unrelated sediment thickness bounds the original fall. For the separate Aso-4 occurrence at 25 see the [Aso-4 audit](../Aso-4/occurrence-review/nojiri.md).

## Reproducing the contact picks

Extract the native rasters with `pdfimages -png -f 45 -l 57 GSJ_MAP_G050_02059_2003_D.pdf c`. Restore polarity, then rotate the Fig. 28 image clockwise through 90°. The following are zero-based pixel rows from the top of the resulting panels. Figs. 33 and 34 have different rulers within one image.

| Figure | Page (PDF leaf) | File suffix | Sites | 5 m ruler ends | Pixels per metre |
|---|---|---|---|---|---|
| 23 | 38 (45) | 000 | 1–3 | 94–1962 | 374 |
| 24 | 39 (46) | 001 | 4–10 | 100–1980 | 376 |
| 28 | 42 (49) | 005 | 11–24 | 161–1671 | 302 |
| 33, left | 47 (54) | 010 | 38–42 | 80–1538 | 292 |
| 34, right | 47 (54) | 010 | 25–29 | 82–1461 | 276 |
| 38 | 50 (57) | 016 | 30–37 | 72–1533 | 292 |

Check against the 50 cm ticks. For a pixel span *s* and scale *h*, round 100(*s* − 6)/(*h* + 4) down and 100(*s* + 6)/(*h* − 4) up in centimetres. This allows three pixels per contact and four pixels per metre of scale uncertainty. Use 12 in place of 6 at 36. For `RecheckY` take the row with most dark pixels (<128) across the 49 pixels centred at LogX within five rows of each pick, averaging ties. A separate visual check put 2 at 600–766, 7 at 155–193, 26 at 248.5–301 and 36 at 294–298 to 338. All are within the allowances.

To inspect the original marked positions and close-ups locally, place the [ledger](churui.csv), 200 dpi sheet and extracted images together and run the following with Pillow. Amber circles mark withheld sections. The contact strokes stop short of the logged centre.

```python
import csv
from PIL import Image, ImageDraw, ImageOps

sheet = Image.open("GSJ_MAP_G050_02059_2003_200dpi.jpg").convert("RGB")
draw = ImageDraw.Draw(sheet)
images = {23: 0, 24: 1, 28: 5, 33: 10, 34: 10, 38: 16}
for r in csv.DictReader(open("churui.csv", encoding="utf-8")):
    x, y = int(r["MapX"]), int(r["MapY"])
    key = r["Candidate"]
    color = "blue" if r["LogX"] else "darkorange"
    draw.ellipse((x-22, y-22, x+22, y+22), outline=color, width=4)
    draw.text((x+23, y-12), key[-2:], fill=color, stroke_fill="white", stroke_width=2)
    sheet.crop((x-105, y-90, x+105, y+90)).save(key+"-site.png")
    if not r["LogX"]:
        continue
    i = images[int(r["Figure"])]
    a = ImageOps.invert(Image.open(f"c-{i:03}.png").convert("L"))
    if i == 5:
        a = a.transpose(Image.Transpose.ROTATE_270)
    x, top, base = (int(r[k]) for k in ("LogX", "TopY", "BaseY"))
    panel = a.crop((x-110, top-95, x+110, base+95)).convert("RGB")
    mark = ImageDraw.Draw(panel)
    for y in (95, base-top+95):
        for l, h in ((5, 78), (142, 215)):
            mark.line((l, y, h, y), fill="red", width=2)
    panel.save(key+"-bed.png")
sheet.save("churui-numbered.png")
```

## Position and overlap checks

Read the numbered black crosses on the 6210 × 4291 sheet. The open boring circles have a different key. Bilinearly interpolate the historical grid using NW, NE, SW, SE pixels (1670,369), (4894,365), (1667,3289), (4899,3285). For east and south fractions *u*, *v* use 143.25 + *u*/4 and 42 + 40/60 − *v*/6 degrees, then Tokyo to WGS84 (EPSG:4301 to 4326, operation 108). The 14 longitude ticks per edge and nine latitude ticks per side agree within four pixels. An independent reading of the red graticule (143°14′46.2″ to 29′46.2″ E, 42°40′9.2″ to 30′9.3″ N) at (1670,369), (4894,366), (1667,3288), (4899,3285) differs by 5.6 m on average and at most 7.5 m. Allow about 150 m for field placement and another 0.4 km if the datum interpretation fails.

A second reader checked the 42 station matches and 27 accepted logs. The roughly 350 m eastward offset of 26 from 25 agrees with p. 46. The closest prior station is Y00-114, 418 m from 22. The reports differ substantially (10 versus 33–38 cm) and lack a shared identifier. Y00-117 resembles 33 and 34 in thickness but lies about 3 km away. Preserve the separately numbered sections without adding them together.

## Fit sensitivity

Steered Phase Shapes increases from 270.9 to 281.6 km³. Geographic holdout loss rises from 1.155 to 1.175. The [joint reconstruction](../../../eruptions/shikotsu-1/README.md) rises from 188.39 to 237.11 km³. Only 16.54 km³ is assigned to the separately mappable package. The remaining 220.57 km³ is unassigned and depends heavily on extrapolation. The new sections constrain the eastern lobe, with possible local redistribution in the uplands. In accelerated refits on 1,440 directions and 385 radii using the same anchored segmented volume calculation, all sites give 281.54 km³. Omitting 22 gives 281.52, dropping Y00-114 and Y00-117 gives 281.12, omitting 22, 26, 34 and 36 gives 280.24, and dropping 30 gives 281.80. Widening every new interval by 2 cm per side gives 281.45.

Further searches for 支笏, 降下, 層厚 and 古砂丘 should pair Nukanai (02053) and Tokachi Ikeda (02043) logs with their own station sheets. Check for dune sand and duplicate locality numbers first.
