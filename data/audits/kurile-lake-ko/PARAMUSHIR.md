# Kurile Lake ash on southwestern Paramushir

[Eight readings](paramushir.csv) · [Numbered locations 51–58](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/kurile-lake-ko/observations/detail-01.png) · [Phase register](../../inputs/kurile-lake-ko-phases.csv) · [Earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/kurile-lake-ko-pre-paramushir-reported.csv) · [Checksums](paramushir-provenance.json)

## Change in the regional reconstruction

The [previous 57-site reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/eruptions/kurile-lake-ko/README.md) uses Angular Reach with regional flanks. The whole-Earth median map integral changes from [67.959 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/kurile-lake-ko/results/angular-reach+regional-flanks/deposit.json) to **63.312 km³** of bulk airfall. The 1 cm outline encloses 49 of 57 sites. The fitted median at B06 is 10.50 cm against 10 cm logged. Onekotan gives 6.76 cm against a 7–11 cm range. Eight readings span only 3.86 km. The closest previous station, LV29-112-2, lies about 72 km from B14. Treat the island as one small survey area when assessing regional support.

The 8 cm reach toward B06 contracts from 254 to 217 km with the eight observations. B06 alone gives 244 km. The two common position shifts leave the revised reach unchanged to the nearest sampled kilometre. C04 omission moves it to 223 km. The full survey has more influence here than either shift. At Onekotan the new median sits below the logged interval. The measured loss increases for geographic blocks and quadrants while outer measured loss decreases. Quadrant coverage is only 79.5%.

**Holding sites out.** The entries below give negative log loss (lower is better), counts and mean fold coverage of nominal 95% measurement intervals. Compare a given observation type within a given split. The sample and folds change between editions. The outer band now also holds out Gz-1 and Gz-2.

**With Paramushir**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.890 (48) | 94.4% | 1.660 (5) | — | 4.264 (4) |
| Quadrants | 2.389 (48) | 79.5% | 2.312 (5) | — | 5.700 (4) |
| Outer distance band | 1.289 (13) | 100.0% | — | — | 2.141 (2) |

**Before Paramushir**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.595 (40) | 95.6% | 1.617 (5) | — | 3.390 (4) |
| Quadrants | 2.012 (40) | 81.1% | 1.966 (5) | — | 5.172 (4) |
| Outer distance band | 1.328 (12) | 100.0% | — | — | 1.867 (1) |

**Sensitivity of the southern reach.** Each row below refits the primary method on the indicated survey. For the last two rows move all eight map proxies together by ±0.0032° latitude and ±0.0050° longitude (about 0.5 km each way). Use the original B06 location for the prediction and the ray from the vent through it. Sample the projected ray at 1 km steps from 1 to 1,200 km. Report the last radius at or above 8 cm. Use the mean of the two independently scrambled WGS84 integrations (4,096 points each) of the median surface for the volume check. These exploratory integrals can differ slightly from the gridded map volumes. They describe input sensitivity, without assigning a probability to the alternatives.

| Survey | Bulk check (km³) | B06 (cm) | 8 cm reach (km) |
|---|---:|---:|---:|
| Previous 49 sites | 67.970 | 13.96 | 254 |
| Previous sites and B06 alone | 66.733 | 12.85 | 244 |
| Omit C04 from the new survey | 64.092 | 10.95 | 223 |
| All 57 sites | 63.323 | 10.50 | 217 |
| Shift toward the northeast | 63.302 | 10.48 | 217 |
| Shift toward the southwest | 63.579 | 10.52 | 217 |

## Which layer belongs to KO?

[Hasegawa et al. (2011)](https://doi.org/10.1016/j.quaint.2011.06.047), *Quaternary International* 246, 278–297, report **10 cm of YA at B06** in [Table 1, p. 284](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content#page=7). The row gives ash fall, thickness in cm and locality. Footnote a accompanies the inferred age. The separate 6 cm entry at B06 belongs to greenish GA. Count the 10 cm once, even though it also appears in the paired YA/GA map.

The yellowish white, well sorted YA is a distinct fall layer (§4.1.1.4, p. 283). [Table 2](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content#page=10) assigns B15-52 to KO and leaves B15-61 (GA) unassigned. The authors correlate YA on glass composition, mineralogy including hornblende and stratigraphy (§7.1.2, p. 290). The peat dates of 7,430 ± 40 below OSC11 at B10 and 8,540 ± 40 radiocarbon years BP below GA at B15 bracket the marker across sections (Table 4, Fig. 8). These are dates on enclosing material. The 7.6 ka radiocarbon age is consistent with the catalogue's 8.40 cal ka. No contour value is used.

[Figure 5, p. 283](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content#page=6) shows YA within the columns at B14, B10, B15, B11 and C04. At B11 the text places 2 cm of peat between YA and the overlying OSC11. Omit that peat, GA, local scoria, the B15 reworked beds and the Lomonosov lava. For B06 and the two unnamed sites the full local bed is inferred from the survey of total thickness by eruptive unit (§3.1) and the authors' direct YA readings without a truncation qualifier. All eight records are complete for the local visible ash. A distal YA bed has no resolved share for KO phases I, II or III. Keep one `undifferentiated_distal` measurement with unknown phase attribution per physical section.

## Field evidence and conflicts

On 26 December 2026 we checked the article's tables, logs, field photographs and the [map of outcrops](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content#page=3). The authors tabulate the YA thickness at B06. The other seven numbers are attached to station marks on the bottom-left [YA / GA panel of Fig. 6, p. 285](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content#page=8). The surrounding panels map different eruptions. The eight labels exhaust the printed YA/GA pairs. Blank marks in that panel and the reported 54 outcrops for the whole project supply no additional depths. The composite section in Fig. 8 repeats the marker.

We searched for the expedition and station codes (Chikurachki, Fuss, Paramushir, B06, B15-52, パラムシル島) through JpGU, KAKEN, CiNii, the Hokkaido records and the Kuril Biocomplexity Project. [KAKEN 17253002](https://kaken.nii.ac.jp/ja/file/KAKENHI-PROJECT-17253002/17253002seika.pdf) supplies project context. No matching station coordinate list surfaced. tDAR and GEOROC access was incomplete. A separate cruise's positions cannot locate these sections. Replace the proxies if expedition GPS records surface.

Hirose et al. (2008) describe this expedition in JpGU V151-P003. The [Japanese account](https://www2.jpgu.org/meeting/2008/program/pdf/V151/V151-P003.pdf) gives 5–10 cm and the [English account](https://www2.jpgu.org/meeting/2008/program/pdf/V151/V151-P003_e.pdf) gives 7–10 cm. Hasegawa et al. also summarize 7–10 cm. The local **6/** at C04 falls inside the Japanese range. Preserve the explicit YA reading with that conflict recorded. Where GA is missing from a pair, the slash leaves that thickness unspecified. No range is copied to individual stations.

## Station overlay and reread

![Locations and original YA and GA pairs for keys 51–58](paramushir-sites.png)

Each row of the [coordinate ledger](paramushir.csv) links a printed pair to a survey point. The two rightmost stations beside B10 carry local IDs E1 and E2 from west to east. Their map symbols are about 0.17 km apart. Their true separation is uncertain. They have distinct matching symbols on both panels. B15 has one pair next to a crowded mark. Use the centre of the joined mark once, supported by the B15 leader, measured section and glass analysis. Do not manufacture another observation. The base camp symbol (BC) supplies no thickness.

| Map key | Local ID | Printed YA/GA | Repeat | KO cm | Evidence |
|---:|---|---|---|---:|---|
| 51 | B06 | 10/6 | 10/6 | 10 | Table 1 and the dot east of BC |
| 52 | B11 | 8/5 | 8/5 | 8 | First inland point on the river |
| 53 | B15 | 8/4 | 8/4 | 8 | Single labelled pair below B11 |
| 54 | B14 | 10/1+ | 10/1+ | 10 | Eastern Fuss slope, qualifier on GA |
| 55 | C04 | 6/ | 6/ | 6 | Local mark, see range conflict above |
| 56 | B10 | 10/3 | 10/3 | 10 | Westernmost of the three southern dots |
| 57 | E1 | 10/ | 10/ | 10 | Middle dot, label beneath |
| 58 | E2 | 9/ | 9/ | 9 | Eastern dot, label to right |

The same reader enlarged the source and rechecked the eight readings against the embedded PDF text (`pdftotext -bbox -f 8 -l 8`). The matching slash tokens check the numerals separately from the position. The overlay residuals in the ledger check the assignment. This is a self-check.

Use the centre of the survey dot or the end of the printed leader in Fig. 3. For both panels use zero-based pixel centres from the upper left with rightward x and downward y. Fig. 3 uses the native 1027 × 944 JPEG. For Fig. 6 render the full uncropped page 8 (595.276 × 793.701 pt, no rotation) with the long side 6,200 pixels. Subtract (1085, 4730) from full-page pixel coordinates to obtain (u, v) in the ledger. The figures use different scales.

Fit an affine transform by least squares using these five dispersed station centres. Each tuple gives Fig. 6 (u, v) followed by Fig. 3 (x, y).

| Station | u | v | x | y |
|---|---:|---:|---:|---:|
| A32 | 330 | 108 | 447.7 | 367.1 |
| B14 | 152.8 | 387.3 | 402.0 | 439.4 |
| C04 | 652.8 | 291.1 | 532.4 | 414.0 |
| A08 | 906.8 | 504.0 | 597.5 | 469.0 |
| B10 | 405.3 | 610.3 | 467.7 | 497.3 |

Use x = 362.26838 + 0.25966367u + 0.00019958v and y = 339.30630 − 0.00109197u + 0.25934726v to check identity. For the five YA marks outside that calibration, offsets are about 93, 42, 4, 2 and 16 m at B06, B11, B15, E1 and E2. B06 is the largest. The transform predicts (491.9, 389.1) there, within a symbol diameter of (492.9, 386.1) at the B06 leader. The site name and Table 1 confirm the match. Use the original Fig. 3 centres for position.

The 155°20′ E and 155°30′ E ticks are near x = 464.5 and 872.5 at y = 35. The 50°20′ N and 50°15′ N parallels are near y = 203.2 and 521.7 at x = 110. The graticule tilts about 0.032 pixel per pixel. The 4 km bar gives about 29 m per pixel and a printed station spans roughly 130–150 m. Use longitude = 155 + 20/60 + (x − 464.5 − 0.032(y − 35))/(12 × 204) and latitude = 50 + 20/60 − (y − 203.2 + 0.032(x − 110))/(12 × 318.5). Thus B06 gives 155.340345° E, 50.282273° N. The map datum is unspecified. Treat these as approximate WGS84 positions, allowing several hundred metres for georeferencing and field generalization. Decimal places are for replay. No observation-specific error variance is known.

## Private visual replay

The article is copyrighted. Use the [original PDF](https://repository.geologyscience.ru/server/api/core/bitstreams/1ffa255d-cba2-4bd8-bee4-8b8a9dd28100/content) to regenerate the full numbered panels and unmarked close-ups locally. Place it as `ko.pdf` with the ledger in a working directory. The code uses Python, Poppler and Pillow. The file numbers match the [archived site index](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/kurile-lake-ko/observations/README.md). Check the eight original crops for each figure against the numbered overlay. Run `python -m benchmarks.minimum_fit_inputs --bed-sums kurile-lake-ko` and `python -m pytest tests/test_phases_schema.py -k kurile` from the repository root for the section and coordinate checks.

```python
from pathlib import Path
from hashlib import sha256
from PIL import Image, ImageDraw, ImageFont
import csv, subprocess

pdf = Path("ko.pdf")
assert sha256(pdf.read_bytes()).hexdigest() == "1160f477af426fa7706d12aab6b0845a361c815c8b09f31a13dbee47380c09c8"
subprocess.run(["pdfimages", "-j", "-f", "3", "-l", "3", pdf, "site"], check=True)
subprocess.run(["pdftoppm", "-f", "8", "-l", "8", "-scale-to", "6200",
                "-singlefile", "-png", pdf, "pairs"], check=True)
assert sha256(Path("site-001.jpg").read_bytes()).hexdigest() == "a6ce7184705d1b0f47a36eaa05f5110724a6b25d48c4d5c85c9fb8148905acf7"
rows = list(csv.DictReader(open("paramushir.csv", encoding="utf-8")))
left = Image.open("site-001.jpg").convert("RGB")
right = Image.open("pairs.png").convert("RGB")
# Callouts have separate tracks for the three adjacent southern marks.
labels = [ (76,-31), (-52,-25), (-86,17), (-66,20), (65,34), (-95,42), (-26,64), (85,-22) ]
for panel, source, dx, dy, size in [(3,left,0,0,4), (6,right,1085,4730,14)]:
    view = source.copy()
    pen = ImageDraw.Draw(view)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size*2)
    for n, (row,(a,b)) in enumerate(zip(rows,labels,strict=True),51):
        x = float(row[f"Fig{panel}_x"]) + dx
        y = float(row[f"Fig{panel}_y"]) + dy
        p = (x + a*size/4, y + b*size/4)
        pen.line((x+a*size/36, y+b*size/36, *p), fill="#c31470", width=max(1,size//5))
        pen.ellipse((x-size,y-size,x+size,y+size), outline="#c31470", width=max(1,size//5))
        pen.text(p, str(n), fill="#9c0753", font=font, anchor="mm", stroke_width=2, stroke_fill="white")
        # Leave the original crop unmarked. Read both sides of the slash.
        w,h = size*14, size*9
        box = (round(x)-w,round(y)-h,round(x)+w,round(y)+h)
        source.crop(box).resize((784,504)).save(f"{n}-fig{panel}.png")
    view.save(f"check-{panel}.png")
```
