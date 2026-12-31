# The Itai-Teragatani excavations and Lake Biwa BB55

[Contact picks and observation crosswalk](itai.csv) · [Input and source hashes](iyo-provenance.json) · [Reported survey](../../inputs/aira-osumi-iyo-reported.csv) · [Phase register](../../inputs/aira-osumi-phases.csv)

Five distal AT beds bring this survey to **355 positions**, with 114 measurements, 33 intervals, 192 minima and 16 ceilings. There are **443 phase entries in 378 sections**, including 148 inferred complete inventories. In each new section the authors identify Aira-Tn ash. The local marker appears enclosed, with no evidence resolving individual airborne contributions. Retain the whole local primary bed once with unknown phase attribution. Aira identification alone cannot determine AT3 or AT4 thickness.

Parallel searches in CiNii Research and J-STAGE on 31 December 2026 UTC covered 琵琶湖 200m 火山灰, BB55, the 1400 m and BIW08 cores, 板井 寺ケ谷 遺跡, Itai-Teragatani and the cited glass and pollen studies. Repeated analyses count once per log. Earlier dating conventions and ages on associated peat do not revise the eruption age.

## Hyogo · 板井・寺ヶ谷

[Minaki (1997), Fig. 1, p. 302](https://www.jstage.jst.go.jp/article/jaqua1957/36/5/36_5_301/_pdf#page=2) (doi:10.4116/jaqua.36.301) reproduces a plan and five sections from [Ooi, Minaki and Noshiro (1990)](https://doi.org/10.1007/BF02348465). The Springer full-text route returned an article page, so the picks below use the published reproduction. The legend separates plain V symbols (ash) from Vs with horizontal dashes (redeposited AT). Follow the low ash between peat beds through the paired logs, excluding the higher Daisen marker.

| Log | Primary AT, cm | Independent evidence or exclusion |
|---|---:|---|
| F14 | 5–10 | Peat above and below. Western thin occurrence, correlated by succession. |
| J16 | 12–17 | Explicit AT label between the C and D horizons. |
| O16 | 9–13 | Same interval between C and D. |
| P11 | 7–12 | Dismiss the separate mixed cap at y 2098–2126. |
| No. 1 | — | Only redeposited AT at x 278, y 292–352. Withhold. |

[Takemura and Danhara (1987), pp. 69–77, Figs. 1–7](https://doi.org/10.4116/jaqua.26.69) support the identification from glass abundance, refractive index and chemistry. The lower horizon at P11, including sample 10, matches BB55 with glass near 1.500. Their Fig. 4 shows about 10–11 cm across the clean lower band. Count P11 once. The higher horizons correlate with Daisen-Hoki and Kikai-Akahoya. Record the analytical glass occurrence in No. 1 separately from the primary sections. The No. 4 profile supplies no further discrete primary AT bed.

[Ooi (1993), pp. 50–51, Fig. 1](https://www.jstage.jst.go.jp/article/hisbot/1/2/1_49/_pdf#page=2) places peat immediately below AT and reports 23,600 ± 200 radiocarbon years BP (KSU-938). Pollen stations P10–14, G14 through O14, I15, K15, M15, G16 through O16, I17, K17 and M17 give 29 occurrences. The reported approximately 20 cm at every station conflicts with the scaled primary beds, even allowing for some redeposition. Use the four individual logs with the explicit facies key. Treat 20 cm once for the excavation as an alternative. No individual thicknesses follow from the ash-top elevation contours. Check plan offsets against the pollen grid with care as the F14 and J16 labels do not align exactly with its lettered stations.

[Yamaguchi, Kubo and Fujita (1989), pp. 233–237](https://doi.org/10.4116/jaqua.27.233) place the road excavation at 上板井 and also describe Kasuga-Nanokaichi. Retain the latter as a lead only. Ash covers part of the site over flood silt. Archaeological areas including C, G–H, M, N and T and the Fig. 2 sections give no uniquely measured primary AT thickness used here.

## Lake Biwa · the 1971 hole

The [earlier review](kawai-2001.md) deferred BB55 for navigation and possible concentration. [Yoshikawa et al. (1986), p. 29](https://doi.org/10.15080/agcjchikyukagaku.40.1_18) describe 44 cm of pale pink glass ash at 26 m. Check the 200 m core sequence in [Yokoyama (1973), pp. 114, 117, Table 3](https://doi.org/10.3739/rikusui.34.111). BB51 above and BB85 below are distinct. [Yokoyama (1986), pp. 653–654](https://doi.org/10.5575/geosoc.92.653) correlates BB55 by glass index. See also the [1987 EDX study](https://doi.org/10.5575/geosoc.93.275). [Machida, Arai and Yokoyama (1991), Fig. 1, p. 440](https://www.jstage.jst.go.jp/article/jaqua1957/30/5/30_5_439/_pdf#page=2) independently shows **44.0 cm** on the BB55 row, glass 1.499–1.501 and AT. Rotate the page clockwise to read the columns.

Use the discrete glass bed enclosed by lacustrine sediment. No separable reworked cap is reported here. Focusing, settling and compaction remain possible. Nearby BIW07-6 records 33 cm while BT10 gives 10 cm, so a sensitivity test should remove BB55 or cap primary thickness at 44 cm. The nearby 1400 m B hole, reportedly about 100 m away, has a correlative B15-2 horizon without a new thickness here. Keep the Takashima-oki core and BIW07-2 through 6 entries once each. BIW07-1 has no visible AT to measure. BIW08-A and B give horizon depths 5.28 and 7.85 m, respectively. [The BIW08-B diatom study](https://doi.org/10.4116/jaqua.53.297) gives no new independent width. The Port Island P2 occurrence repeats earlier evidence.

## Reproducing the picks and navigation

Use unrotated J-STAGE PDFs, with pixel origin at upper left. Names refer to the linked papers. The receipt lists all fetch URLs and hashes. Use [Takemura et al. (2010), pp. 148–149](https://doi.org/10.4116/jaqua.49.147) for the lake map and table.

```sh
pdftoppm -f 2 -l 2 -scale-to 5000 -x 875 -y 1560 -W 1800 -H 2720 -singlefile -png Minaki1997.pdf logs
pdftoppm -f 6 -l 6 -scale-to 3960 -x 260 -y 1280 -W 765 -H 678 -singlefile -png Takemura1987.pdf P11
pdftoppm -f 2 -l 2 -scale-to 3960 -x 304 -y 1284 -W 856 -H 934 -singlefile -png Takemura1987.pdf inset
pdftoppm -f 2 -l 2 -scale-to 3950 -x 465 -y 1060 -W 370 -H 310 -singlefile -png Takemura2010.pdf lake
```

* On logs, ticks 211 and 208 m lie at y 188 and 2103. For D = BaseY − TopY at LogX, take floor(300 × (D − 12)/1925) and ceil(300 × (D + 12)/1905) in cm. This allows six pixels per contact and ten across the ruler. In the separate P11 crop compare y 290 to the sloping base at y 453–471, about 410 pixels per 25 cm.
* Register inset to the GSI standard tiles at zoom 15, x = 28685–28687 and y = 12967–12969, in a 768 × 768 Web Mercator mosaic. Fit an affine transform by least squares. The 220 and 213 m points and two shrines give (444,367) → (657,139), (597,642) → (726,268), (557,489) → (703,195) and (326,818) → (599,343). Residuals are under 4 pixels. The site (431,628) maps to (648.21,257.85), about 135.170640° E, 35.101869° N beside today's expressway and near the GSI 上板井 locality. Ooi's printed 135°09′26″ E, 35°05′53″ N falls in hills west of the excavation both literally and with a Tokyo datum adjustment. Prefer the marked location matching road, valley and village. Allow 1 km or more for shared uncertainty.
* Use the north-up logs plan, 107 pixels per 10 m. Anchor the four-dot centroid (1448.25,1050.5) on the registered site. Divide east and north offsets in metres by 91,200 and 110,950 respectively for degree shifts. The points represent distinct exposures clustered within one excavation. Their shared location error greatly exceeds the apparent coordinate precision. Test them as one group.
* In lake interpolate longitude from BIW07-1 (135,234) to BIW07-6 (220,198) using x and latitude using y. Their Table 1 coordinates are 136°00′05.9″ E, 35°12′57.5″ N and 136°02′51.89″ E, 35°13′59.02″ N. Take the western BB square at (172,202) and allow 2 km for symbol displacement. [Horie (1973), p. 51](https://doi.org/10.3739/rikusui.34.49) and [Fuji and Horie (1977), p. 139](https://doi.org/10.2183/pjab1945.53.139) place the drilling between Ōmi-Maiko and Okinoshima in about 65 m of water. Treat the coordinate as a map estimate.

### Local comparison panels

Keep publisher images local. Place itai.csv beside the output from Poppler. This labels the maps and creates identically keyed close-ups including No. 1 and the mixed cap above P11.

```python
import csv
from PIL import Image, ImageDraw

rows = list(csv.DictReader(open("itai.csv", encoding="utf-8")))
rows.append(dict(EvidenceID="No1", MapX=1241, MapY=662, LogX=278, TopY=292, BaseY=352))
for panel in ("logs", "lake"):
    raw = Image.open(panel+".png").convert("RGB")
    view = raw.copy()
    pen = ImageDraw.Draw(view)
    for record in rows:
        key = record["EvidenceID"]
        if (key == "AT-BB55") != (panel == "lake"):
            continue
        x, y = int(record["MapX"]), int(record["MapY"])
        raw.crop((x-70,y-70,x+70,y+70)).resize((560,560)).save(key+"-map.png")
        color = "#ac1b0a" if key == "No1" else "#007957"
        pen.ellipse((x-11,y-11,x+11,y+11), outline=color, width=2)
        pen.text((x-50,y-32), key, fill=color, stroke_fill="white", stroke_width=2)
        if panel == "logs":
            cx, a, b = [int(record[k]) for k in ("LogX", "TopY", "BaseY")]
            raw.crop((cx-92,a-90,cx+92,b+90)).save(key+"-log.png")
    view.save(panel+"-overlay.png")
```
