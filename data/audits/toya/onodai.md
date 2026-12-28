# Tōya ash at Ōnodai in the Takanosu Basin

The [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/toya-takanosu-reported.csv) and [fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/toya-takanosu-fitting.csv) now contain **94 sites**. Six new high-terrace logs join O91-D. The recovered map moves D **604 m north-northwest** from the [previous proxy](README.md#takanosu-basin-high-terraces) at 140.3613° E, 40.1738° N to 140.3597° E, 40.1791° N. Keep its 15–20 cm range once. The 54 measurements, seven minima, nine ceilings and 24 intervals correspond to 85 complete and nine partial [sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/toya-phases.csv). [All ten logs](onodai.csv) · [Checksums](takanosu-provenance.json) · [Previous edition](terraces-provenance.json)

![Ōnodai letter positions, the change at d and comparison of the seven scaled widths with the adopted ranges](figures/onodai-check.png)

## Evidence for seven distinct beds

[Otsuki (1991), 秋田県鷹巣盆地における中部更新統盆地埋積層と高位段丘](https://doi.org/10.5026/jgeography.100.7_1077) explicitly joins letters a–j on [Fig. 6, p. 1085](https://www.jstage.jst.go.jp/article/jgeography1889/100/7/100_7_1077/_pdf#page=9) to [Fig. 7, p. 1087](https://www.jstage.jst.go.jp/article/jgeography1889/100/7/100_7_1077/_pdf#page=11). Each of a–g has its own ash mark (key 2) at the Tōya correlation line, with weathered deposits above and below. Upper Hpfl and Opfl are Towada units. The question marks along Opfl do not interrupt the lower Tōya tie. Table 2, p. 1083, gives Tōya glass chemistry at **c, d, e and g**. The attribution at a, b and f follows the field correlation. Table 5, p. 1088, reports centimetres of weathered cover between horizons and below Tōya. Those thicknesses and the 30 and 95 ka ages assumed for accumulation rates supply neither bed measurements nor local eruption dates.

| Log | Terrace | Drawn span in px | Scaled cm | Adopted cm | Table 5 cover below Tōya, cm |
|---|---|---:|---:|---:|---:|
| a | T-H1 | 284–310 | 27.7 | 20–36 | 415 |
| b | T-H1 | 297–312 | 16.0 | 15–20 | 305 |
| c | T-H1 | 279–313 | 36.2 | 28–44 | 355 |
| d | T-H2 | 297–315 | 19.1 | 15–20 | 125 |
| e | T-H3 | 296–314 | 19.1 | 15–20 | 120 |
| f | T-H3 | 296–314 | 19.1 | 15–20 | 75 |
| g | T-H3 | 295–314 | 20.2 | 15–20 | 90 |
| h, i, j | T-L1a, b, c | — | — | hold | — |

**How the range transfers.** The text on pp. 1086–87 describes 15–20 cm in a well-preserved sequence. It gives no individual values. At b and d–g the separately drawn beds agree within line width. Apply that common range at each supported exposure. This is one account with shared uncertainty. At a and c, the graphic places the upper contacts appreciably higher. Retain the individual graphical intervals, with schematic exaggeration a possible alternative. Test removing a and c or the six newly located stations together. No additional regional row enters. At h–j, the lower terraces lack the individual ash symbol and the Table 5 tie. These yield no numerical limits.

Both contacts within continuing cover support inferred local completeness, conditional on preservation through soil formation. The ash identity does not distinguish eruptive pulses. Keep each as one `undifferentiated_distal` record with unknown phase attribution. The closest two accepted letters, d and f, are 1.24 km apart. Their location allowances overlap, but they occupy different terrace units and have different overlying and underlying sequences. The nearest outside section is T042 at Noshiro, 23.35 km from e.

## Station registration

Coordinates are **letter centres**, with a working allowance of about 1 km for graphic placement and registration. A glyph spans roughly 20–30 px at about 7.2 m/px in the high-resolution crop. The adjacent numbers 1–34 belong to a separate locality series for the basin fill. Only letters identify the Fig. 7 profiles. The letter symbols supply no point coordinates or leaders. Fig. 6 lacks a geographic grid.

Use the [16 river controls](../../sources/toya/onodai/onodai-controls.csv) on the 1550 px full page and [GSI standard map](https://maps.gsi.go.jp/#13/40.1791/140.3597/), zoom 13. Tile offsets are measured from the northwest corner of tile 7287/3093 in the 6 × 6 mosaic, 256 px per tile. The Web Mercator scale is about 14.6 m/px. Fit a single affine map to the eleven rows marked fit. The root-mean-square fit error is 168 m, maximum 300 m. Five separate checks give a root-mean-square error of 276 m and maximum 468 m at the southern Ani bend, control 14. These are same-reader checks on generalized river bends. Channel migration and site placement can add error. The accepted b and c letters project outside the fitted control polygon on its eastern side. At d crop (744,1682) becomes page (595.41,630.69), then tile offsets approximately (759,766).

A [GSI elevation check](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=140.3597&lat=40.1791&outtype=JSON) at a–g gives 76.8, 102.1, 106.0, 80.8, 83.4, 77.1 and 78.3 m respectively. Compare T-H1 at 105–127 m, T-H2 at 77–105 m and T-H3 near 70–90 m on pp. 1085–86. **A is low** near the present airport and b is marginal. Within about 1 km of a, [GSI terrain](https://maps.gsi.go.jp/development/ichiran.html) (DEM zoom 14, x 14579–14580 and y 6190–6191) reaches about 104 m. The modern surface and generalized lettering cannot verify an individual cut. Keep the plotted proxies and revisit these two first if the field register surfaces. Do not move them to force an elevation match.

## Replay from an authorized copy

No permission to republish the article panels or basemap is assumed. The [source record](../../sources/toya/README.md#takanosu-basin) and receipt identify the inputs. PDF pp. 9 and 11 have unrotated 516 × 729 pt pages. Use PyMuPDF grayscale, upper-left origin, x right and y down, pixel indices starting at zero. Recreate the 1445 × 2396 and 1393 × 535 px crops and the numbered checks in a temporary directory with the ledger, controls and PDF. The full page carries all ten labels. The second crop covers the seven ash picks. Inspect h–j on the full page.

```python
import csv, math, fitz, numpy as np
from PIL import Image, ImageDraw

def rows(name):
    with open(name, encoding="utf-8") as f:
        return list(csv.DictReader(f))

doc = fitz.open("Otsuki-1991.pdf")
def render(n, h):
    pix = doc[n-1].get_pixmap(matrix=fitz.Matrix(h/729, h/729),
                              colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)

page = render(9, 5800)
plate = page.crop((1484, 678, 2929, 3074))
logs = render(11, 3900).crop((557, 401, 1950, 936))
marked = page.convert("RGB")
draw = ImageDraw.Draw(marked)
controls = [r for r in rows("onodai-controls.csv") if r["Role"] == "fit"]
a = np.array([[float(r["PageX"]), float(r["PageY"]), 1] for r in controls])
b = np.array([[float(r["TileX"]), float(r["TileY"])] for r in controls])
m = np.linalg.lstsq(a, b, rcond=None)[0]
for r in rows("onodai.csv"):
    name = r["Candidate"]
    x, y = int(r["MapX"]), int(r["MapY"])
    plate.crop((x-60, y-60, x+60, y+60)).resize((360, 360), 0).save(name+".png")
    x, y = x+1484, y+678
    draw.ellipse((x-28, y-28, x+28, y+28), outline="red", width=3)
    u, v = np.array([x*1550/5800, y*1550/5800, 1]) @ m
    lon = (7287+u/256)*360/8192-180
    lat = math.degrees(math.atan(math.sinh(math.pi*(1-2*(3093+v/256)/8192))))
    assert (round(lon,4), round(lat,4)) == (float(r["Lon"]), float(r["Lat"]))
    if r["LogX"]:
        z = int(r["LogX"])
        span = int(r["BaseY"]) - int(r["TopY"])
        bounds = (15,20)
        if name in ("O91-A", "O91-C"):
            bounds = (math.floor(100*(span-6)/97), math.ceil(100*(span+6)/91))
        assert bounds == (int(r["Lower_cm"]), int(r["Upper_cm"]))
        logs.crop((z-56, 150, z+56, 410)).resize((336, 780), 0).save(name+"-log.png")
    else:
        assert r["Decision"] == "hold" and not r["Kind"]
marked.save("takanosu-letters.png")
```

The metre marks around y 122, 216, 310, 405 and 500 give about 94 px/m. Allow 91–97 px/m and ±3 px per contact for line thickness. At a and c, for span D use floor(100(D−6)/97) and ceil(100(D+6)/91). A second ink check on 28 December 2026 averaged ties for the darkest horizontal run (grey <128) within five rows, using x±21 at each `LogX`. Top/base pairs were 285.5/310.3, 296.8/312.3, 279/313.3, 297/315.5, 296.5/315.5, 295.5/314 and 294.5/313.5. A separate visual reread confirmed the marks and all letter associations. This checks extraction only. Replaying the two crops from the journal PDF reproduced both working images exactly. The registration reproduced the ten ledger positions. Removing the six additions and restoring D’s prior proxy and reference reproduced all three hashes of the previous edition.

## Influence of Ōnodai

The [94-site SPS fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/eruptions/toya/README.md) gives **37.62 km³** against 38.34 in the previous edition. The seven local median predictions span 10.85–10.99 cm. All fall below their reported ranges. At the same 193 × 720 resolution, excluding the two thick profiles a and c raises the estimate to 37.98 km³. Separately dropping a and b gives 37.74 km³. Both checks keep the revised position of d. Geographic negative log score improves from 1.44 to 1.43 while distal score worsens from 0.91 to 0.95. The observations constrain one small part of the dispersal area and may share local preservation effects.

## Search and gaps · 28 December 2026

J-STAGE returned the complete article at the earlier hash after the [previous retrieval gap](higashino.md). The article, caption, tables, references and CiNii searches for `秋田県鷹巣盆地 高位段丘`, `Takanosu Basin Otsuki` and `鷹巣盆地 大野台` led to [Otsuki](https://cir.nii.ac.jp/crid/1390001204229776128) and the [earlier landform study](https://cir.nii.ac.jp/crid/1390282679310594816). Neither the catalogue nor the article yielded a station register with coordinates or a separate thickness table. Queries for `大野台 高位段丘` and `鷹巣盆地 洞爺火山灰` gave no matches. An original field notebook or a second account with individual bed thicknesses would supersede the shared range.

The wider `Toya tephra Akita` and `Toya tephra Japan Sea` searches returned the Anden coast already represented by T044, an [Oga soil-glass study](https://cir.nii.ac.jp/crid/1390308751666124288) and [RC1408](https://cir.nii.ac.jp/crid/1390001205694706048). The abstracts do not resolve a new in-place Tōya thickness. [IODP 346, U1424](https://publications.iodp.org/proceedings/346/105/105_t1.htm) provides positions, but its [visible beds](https://publications.iodp.org/proceedings/346/105/105_t3.htm) lack individual eruption assignments. A depth-specific chemical tie could unlock these offshore leads. [GSJ Iwagasaki 06068, pp. 51–53](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_06068_1997_D.pdf#page=57) names the regional marker. None of the four Fig. 44 columns explicitly labels it. No layer was assigned by stratigraphic spacing alone.
