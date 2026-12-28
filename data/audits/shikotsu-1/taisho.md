# Spfa1 in the Taishō terrace sections

The [333-site survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/shikotsu-1-terraces-reported.csv) adds **27 numbered sections** in central Tokachi. The [ledger](taisho.csv) records all 36 columns of Figs. 9–12, contact picks, review readings, map positions and decisions. The [fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/shikotsu-1-terraces-fitting.csv) preserves the 24 intervals and uses three lower limits at 27, 63 and 60 cm. The [phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/12cc05849f21596559eb24d18d4d1d60aebe6d0d/data/inputs/shikotsu-1-phases.csv) has 344 readings at 336 distinct sections, 270 judged complete and 66 partial. [Source and input hashes](terraces-provenance.json) · [Previous edition](outcrops-provenance.json)

## Field evidence

[Kosaka et al. (1979), Geology of the Taisho District, GSJ sheet 02052](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02052_1979_D.pdf#page=22) report their 1970s survey and related Tokachi group fieldwork. Check the [Japanese text](https://www.gsj.jp/data/openfile/no0775/02052_1979/index.html), §§V.1–8, VII.5–7 and VIII.1. The prose and tables give unit descriptions, radiocarbon determinations, local thicknesses of some packages and dune stratigraphy. The [catalogue](https://www.gsj.jp/Map/JP/geology4-2.html#02052) supplies a map, raster georeferencing and report. I found no table of paired Spfa1 thicknesses and coordinates for these numbered exposures. Use the field columns for the missing local thicknesses and the companion sheet for the matching numbered crosses. No isopach readings enter.

In the [Fig. 8 key](../../sources/shikotsu-1/taisho/0.png), paired strokes identify fall pumice. Read the band tied to Spfa1. Exclude separate Spfa2, the orange pumices, scoria, brown loam, peat and younger En-a. The authors distinguish the elongated, glass-rich upper pumice from the quartz-rich lower unit. Their historical dates refer to regional marker correlations. The measurements supply no independent local age. As at [Chitose](chitose.md), use `Spfa1_package` for the named pumice fall. No isolated thickness follows for individual A or B pulses, later ash accompanying the currents or terminal F. See [Opoppu and the offshore logs](PHASES.md). Infer complete **local** retention only for the bounded pumice bands in continuing logs, assuming limited transport and comparable packing. These are buried thicknesses. Compaction, wind erosion or undetected admixture may affect them.

| Original column group | Scale and reading decisions |
|---|---|
| [Fig. 9, p. 19](../../sources/shikotsu-1/taisho/1.png) | At right y 133–381 spans 100 cm. Use 2.44–2.52 px/cm. Accept 13, 18 and 19 between contacts. At 14 the top edge coincides with the start of the drawing. Use the preserved 27 cm minimum. The unlabelled pumice at 15 cannot confidently be separated from En-a or older pumice. No identifiable separate Spfa1 at 16 or 17. |
| [Fig. 10, p. 20](../../sources/shikotsu-1/taisho/2.png) | Accept 1, 11, 20 and 21. This panel has no independent ruler. The bounded red-brown loam at 1 spans y 914–1229 and is about 120 cm on p. 21, giving 2.63 px/cm. The 49–51 px columns and spacing match the adjacent panels at 300 dpi, around 2.47 px/cm. Use 2.40–2.75 px/cm to include both readings and roughly 4% extra tolerance. A different drawing scale would invalidate these four intervals. The deep 300+ and 200 markings are by broken gravel columns. |
| [Fig. 11, p. 22](../../sources/shikotsu-1/taisho/3.png) and [p. 23](../../sources/shikotsu-1/taisho/4.png) | Left ruler y 144–391 spans 100 cm. Use 2.43–2.51 px/cm across the continuous heading and 300 dpi panels. Accept 22–29 and 30. At 30 take clean pumice alone to y 505 for the low endpoint and include the entire underlying gravelly pumice to y 547 for the high endpoint. This assumes mixing confined to the retained basal zone. At 24 gravel-bearing loam lies below the thin bed. Sites 8 and 9 illustrate older gravel. The laminated beds at 71 are explicitly secondary on p. 21. |
| [Fig. 12, p. 24](../../sources/shikotsu-1/taisho/5.png) and [p. 25](../../sources/shikotsu-1/taisho/6.png) | Left ruler y 132–378 spans 100 cm. Use 2.42–2.50 px/cm for both panels, with matching column widths. Accept 2, 10, 12, 31–34 and 37–39. At 32 the cut ends in pumice. At 37 and 38 distinguish the separate underlying Spfa1 from the thick En-a zones. At 36 the log ends in En-a. At 35 and 72 the source identifies composite dunes with redistributed Spfa1 (pp. 23–24 and §VIII). Multiple sand layers do not establish a primary stacked thickness. |

At **10, Minami-Aikoku**, p. 23 associates about 80 cm with the Spfa1-bearing brown loam. The drawing places that package between En-a and gravel at y 410–621, about 86 cm. Only the labelled fall pumice spans 486–521, about 14 cm. Use **11–17 cm**. Reading the prose as 80 cm of pure pumice conflicts with the uninterrupted scaled log. At **12** the Spfa1-labelled band is broken within the drawing. The figure prints 153 near its base and 300 against the lower clay, which the text describes as 3 m. The former could likewise give a full thickness of 153 cm, but the column includes another pumice interval at y 689–788 separated by fine beds and lacks an explicit bracket for 153. Count only the two visible segments of the lower named bed. The field description on p. 22 supports thick pumice over the Biraotori clay. Use **≥63 cm**, leaving the break and upper part unresolved.

## Replay

The [source credits](../../sources/shikotsu-1/README.md#taishō-terrace-logs) describe the GSJ extracts. Run `pdfimages -f 22 -l 29 -png GSJ_MAP_G050_02052_1979_D.pdf d`. Images 000–006 are single-bit stencils. Restore black ink on white using `convert d-001.png -negate -strip 1.png` and likewise for the other numbers. Each linked original has its own upper-left origin. Coordinates increase right and down, first pixel indexed 0. Read at LogX in [the ledger](taisho.csv). The 100 cm rulers allow two pixels per tick. Allow 3 px per contact for ink width and uncertainty. Sum visible spans d, subtract 6 px per span and divide by the highest allowed px/cm, rounding down. For a closed bed add 6 per span to the largest supported span and divide by the lowest calibration, rounding up. For example, 13 has 117 px, giving 44–51 cm. At 12 the visible 82 and 88 px give floor((170 − 12)/2.50) = 63. At 32 stop at y 708 inside the wavy end.

On 27 December 2026 I checked the labels and reread each picked edge using the darkest horizontal rule within ±6 rows. `SelfCheckY` averages tied rows with the most pixels below grey 120 in columns x−19 through x+18. All picks agree within one pixel except the open end at 32 (714, six pixels deeper). Keep the shallower visible span. This is a self-check of the same printing.

### Survey positions

The [original numbered 6110 × 4192 map](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_02052_1979_200dpi.jpg) locates the exposures. Use the cross centres, checked a second time on 216 × 120 native-pixel cuts centred on every final pick. The upper-left crop of the field area begins at (1710,360), width 3230 and height 2950. The frame bounds are 143°00′–143°15′ E and 42°50′–42°40′ N. The [Iwate sheet review](../toya/rikuchu-ono.md) uses the same calculation with its own corners. Invert bilinear interpolation through NW, NE, SW and SE. Use the Tokyo datum as a historical assumption and convert to WGS84 using pyproj 3.8, longitude first. The four corners are exact by construction.

```python
import numpy as np
from pyproj import Transformer

def position(x, y, corners, west, north):
    a, b, c, d = np.array(corners)
    u = v = 0.5
    for _ in range(6):
        u, v = np.linalg.solve(np.array([b-a, c-a]).T,
                               np.array([x, y])-a-u*v*(a-b-c+d))
    return Transformer.from_crs(4301, 4326, always_xy=True).transform(
        west+u/4, north-v/6)

frame = [(1723,386), (4933,386), (1712,3289), (4931,3286)]
print(position(1869,1289,frame,143,42+50/60))  # 143.00775, 42.78400
```

Held-out north ticks at 1′, 5′, 6′, 7′, 8′, 9′, 13′ and 14′ read x ≈ 1939, 2795, 3008, 3221.5, 3435, 3649, 4505.5 and 4720. Against x = 1723 + 214 × minutes the maximum residual is 2 px (13 m). The west 45′ mark near y 1837 agrees within 1 px. Ground scale is about 6.4 m/px. Allow about 150 m including 10–14 px markers and field placement. An incorrect datum could shift the whole sheet by about 0.4 km. [GSI zoom 13](https://maps.gsi.go.jp/#13/42.7904/143.0226/) places 1, 20 and 11 along the same river bank as on the geological sheet, near (57,219), (143,168) and (167,144) from tile 7350/3016. This checks geography only.

The external map retains the original numbered labels and background. Reproduce the full review and local details from an authorized copy with the following commands in the audit directory. No separate republication of the topographic base is assumed.

```python
import csv, subprocess
src = 'GSJ_MAP_G050_02052_1979_200dpi.jpg'
draw = []
for row in csv.DictReader(open('taisho.csv')):
    x, y = int(row['MapX']), int(row['MapY'])
    colour = '#008574' if row['Decision']=='accept' else '#c54a00'
    draw += ['-stroke',colour,'-draw',f'circle {x},{y} {x+10},{y}']
    subprocess.run(['convert',src,'-crop',f'216x120+{x-108}+{y-60}',
                    '+repage','-sample','200%',row['Candidate']+'.png'],check=True)
subprocess.run(['convert',src,'-fill','none','-strokewidth','2',*draw,
                'taisho-numbered.png'],check=True)
```

### Repeats and remaining leads

* The closest pair 2 and 12 (160 m) has separate cross labels, distinct cap strata and different Biraotori contacts. Sites 13 and 14 (223 m) also differ in cover. All four and 19 sit west of the Satsunai channel. The [N00-02 log](../toya/tokachi.md#inland-tokachi) maps east of it, with 17–24 cm above Kt-1. Its 3 km positional allowance overlaps 19, 0.53 km away, but that bed is 67–75 cm. Retain the separate field logs.
* At 11, S003 lies 0.62 km away and gives 30 cm against 51–64 cm. At 27, the broad deformed S061 range comes from a different section about 0.96 km west. Y00-103 lies about 1.2–2.5 km from 24, 23, 1 and 25. Only 25 is compatible with 37 cm. Separate authorship, cross locations and independent logs favour inclusion. Recheck for repeats if the Yamagata notebooks surface. Test omission of the entire group, the borrowed Fig. 10 calibration, and sites 10, 12 and 30.
* The search used 支笏降下軽石, 十勝平野, 大正, Spfa1, Spfa-1, 古砂丘, 中ノ川 and 層厚 in [GSJ 775](https://www.gsj.jp/data/openfile/no0775/index.html) and CiNii. The [Taiki sheet](https://www.gsj.jp/data/openfile/no0775/02064_1974/index.html) gives up to 105 cm in the Nakanokawa drainage and about 40 cm on average in the plain. Neither specifies a single section. The [Mukawa report](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_04054_1960_D.pdf#page=29) ties unit b to Shikotsu, but the columns include unnamed or district-scale sites, open bases and likely overlap with the Chitose locations. Resolve the original cuts before fitting them. Searches in Oiwake, Hayakita, Tomikawa, Monbetsu and Shizunai did not yield a further securely linked measurement. The Obihiro 空港南A excavation report [139019](https://doi.org/10.24484/sitereports.139019) returned HTTP 429. Check primary versus dune facies there if available.
* CiNii searches for `Shikotsu tephra core Pacific`, KH81-3-2 and KH77-1-6 returned the already inspected regional studies or no relevant contacts. The palaeomagnetic abstract on time breaks between fall and flow compares B3 and C1 and labels B3 a current deposit. The earlier [phase assessment](PHASES.md) stands. Neither the archival leads nor the pre-existing GSJ occurrence symbols supply new increments.

## Survey sensitivity · 27 December 2026

The published Steered Phase Shapes volume rises from 258.61 to **266.63 km³**. Sparse offshore control still limits the eastern lobe. The diagnostic estimate shifts from 258.59 to 266.61 km³. Independently omitting the four Fig. 10 columns without a separate scale, the three more difficult contact interpretations (10, 12 and 30), or all three new minima gives 266.45, 266.45 and 266.47 km³, respectively. These checks largely retain the survey shift.

The [measured negative log scores](../../../eruptions/shikotsu-1/results/steered-phase-shapes/README.md) fall in all three designs. Distal loss falls from 1.330 to 1.303 while nominal 95% distal coverage falls from 97.0% to 95.5%.

Diagnostic refits use the same SPS policy and segmented thinning on 1,440 angles and 385 radii. They test sensitivity to field choices. Survey revisions can also change the holdout groups. Lower loss is better.
