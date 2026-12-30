# Four Spfa1 sections in western and southern Tokachi

[Ono & Hirakawa (1974), 十勝平野西・南部の火山灰層序](https://doi.org/10.4116/jaqua.13.35) · [Field ledger](ono.csv) · [Source and input hashes](taiki-provenance.json) · [Phase assignments](../../inputs/shikotsu-1-phases.csv)

The [map on p. 38](https://www.jstage.jst.go.jp/article/jaqua1957/13/2/13_2_35/_pdf/-char/ja#page=4) keys eleven [columns on p. 39](https://www.jstage.jst.go.jp/article/jaqua1957/13/2/13_2_35/_pdf/-char/ja#page=5). Four add individually resolved fall intervals. The survey now has 443 sites. The register has 455 readings at 447 sections, 370 complete and 77 partial.

![Numbered sites compared with earlier observations and thickness readings](figures/ono.png)

## Reading the fall bed

Follow the connected boundaries through Fig. 3, using the Spfa1 labels beside 1 and 7 and the paired V pattern for pumice fall. The upper loam contains several pumices. Stop above the thinner Spfa2 where present. Exclude intervening loam, higher E-a and Ta-d, the deeper RP and HP succession, TBS scoria and remobilised sand. On p. 45 the black volcanic sand near Nakano concerns TBS. It supplies no second Shikotsu reading. Table 2 and the mineral descriptions on pp. 42–43 support the authors’ identification. The table's 40–100 cm is a regional summary. Its triple asterisk pools observations across the study area. The sample footnote for station 7 does not fix a thickness there.

Use the named **Spfa1 package**. The columns provide no separate A–F widths or additional airborne bed assignable to the eruption. Infer local completeness from the enclosed fall band and continued profile both above and below. This assumes that no substantial fall was removed or concentrated. Frequent deformation by frost makes this uncertain. Width intervals below describe reading uncertainty alone.

| Fig. 3 | Locality | Top–base px | cm | Comparison with earlier records |
|---|---|---:|---:|---|
| 4 | Sakashita | 229–265 | 24–35 | KS79-14 at Kyōwa is 1.25 km away and thicker at 43–49 cm. KS79-26 at Kōnan, about 1.8 km away, is a possible match at 29–35 cm. |
| 7 | Southwest of Hirono | 298–361 | 45–57 | TS79-25 at Motoimatsu is 1.21 km away and thinner at 37–44 cm. TS79-21 at Kamifushiko, about 1.6 km away, gives 49–62 cm. |
| 9 | East of Bisei River | 277–327 | 35–46 | OB81-14 is 2.50 km away and records 13–20 cm. |
| 10 | Nakano | 281–324 | 29–41 | S004 is 1.47 km away and gives 70 cm. |

These four have distinct map positions and no established reuse of one of the registered cuts. The distances are between reconstructed points. All lie within the positional uncertainty of a prior record. In particular, check for later resurvey of 4 and 7 together. Thickness differences alone cannot exclude a repeated exposure. Test omission of that pair, omission of the whole study, widening both limits outwards by 5 cm and using the untransformed datum.

**Other columns.** Nos. 1 and 2 fall in the Nozuka and Aiboshima groups, near S032 and TK74-66B80708 respectively. The authors also compare those two sequences with Tokachi Research Group (1972a) on p. 45. No. 3 is within a kilometre of CH03-19 and CH03-14. Nos. 5, 6 and 8 fall close to NU89-14, TS79-18 and TS79-22. No. 11 shares the station district of CHI-SY. Keep the 8–19 cm reading separate from that 35 cm report pending identification of the actual faces. None of these seven enters again.

**Separate sketches.** The crosses marked Loc. 1–4 in Fig. 2 have their own numbering. Loc. 2 on the Monbetsu right bank is the type exposure on p. 39 and Fig. 4B. Keep the stated approximately 50 cm and the warning about long-wave involution in the ledger. S007 is 0.51 km away at 30 cm. Three further sketches give approximate checks where dot patterns grade into the host. Hold these as well.

| Sketch | Map pixel | Approximate position E, N | Reason to hold |
|---|---|---|---|
| Fig. 4A, Loc. 1 | 856,1166 | 143.320, 42.307 | The upper band occupies only a few tens of pixels in a 30 m section. S068 is 0.85 km away. |
| Fig. 4C, Loc. 3 | 746,1139 | 143.232, 42.322 | Roughly 0.55 m near Nakarakko (about 57 px, 104 px/m). S006 gives 61 cm at 0.79 km. |
| Fig. 9A, Loc. 4 | 611,794 | 143.123, 42.529 | Roughly 0.55 m on the Nakano River (about 55 px, 99 px/m). KS79-09 and KS79-08 lie within 1 km with very different widths. The older comparison in Fig. 9B cannot establish a new exposure. |

## Position check

The west meridian reads 142°45′ and the east appears to read 143°15′. Taken literally they span about 41 km at 42.6° N. The 20 km bar from x 926 to 1234 instead gives about 61 km across the 934 px gap. Interpret the east line as **143°30′**, a span of 45′. Latitude runs from 42°50′ to 42°20′. Use the four crossings NW (143,279), NE (1077,282), SW (140,1114), SE (1076,1118). This exactly fits the four controls. From each numeral centre, iterate from u = v = 0 eight times.

```python
from pyproj import Transformer
u = v = 0
for _ in range(8):
    u = (x - 143 + 3*v) / (934 + 2*v)
    v = (y - 279 - 3*u) / (835 + u)
east, north = 142.75 + .75*u, 42 + 50/60 - .5*v
lon, lat = Transformer.from_crs(4301, 4326, always_xy=True).transform(east, north)
```

Apply the transformation to unrounded coordinates. The historical Tokyo datum is an assumption. Compare label centres with the [GSI address search](https://msearch.gsi.go.jp/address-search/AddressSearch?q=新吉野駅), using ellipsoidal WGS84 distances. None of these six checks set the transformation.

| GSI search | Pixel | GSI E, N | Corrected km | Printed km |
|---|---|---|---:|---:|
| 北海道帯広市 | 687,144 | 143.196228, 42.924175 | 1.32 | 13.01 |
| 北海道中川郡池田町 | 1054,130 | 143.448532, 42.929008 | 2.37 | 17.54 |
| 北海道清水町御影 | 395,105 | 142.951462, 42.964840 | 2.72 | 6.37 |
| 北海道中札内村 | 692,532 | 143.134399, 42.697865 | 4.55 | 7.83 |
| 新吉野駅 | 1241,389 | 143.6082754, 42.7783799 | 1.74 | 22.46 |
| 北海道大樹町 | 832,846 | 143.278992, 42.497696 | 1.74 | 13.44 |

Allow around 3 km, possibly 5 km. These labels represent districts and may be offset. Nos. 9 and 10 extend north of the upper control line, 11 east of the right line. Six decimals preserve the calculation.

## Replay the map and contacts

Use the [source PDF](https://www.jstage.jst.go.jp/article/jaqua1957/13/2/13_2_35/_pdf/-char/ja), SHA-256 `18c5e4d8b5ecf93424548013c5c15ccc3197f9b7f5f14242153a23d6ebe622fd`. In a local directory with the PDF named `ono.pdf` and the ledger, run the following commands.

```sh
pdftoppm -singlefile -scale-to 3300 -gray -png -f 4 -l 4 ono.pdf f4
pdftoppm -singlefile -scale-to 3300 -gray -png -f 5 -l 5 ono.pdf f5
```

Pixel origins are the upper left of each crop. The 0, 1, 2 and 3 m ticks lie near y 90, 214, 337 and 460–461. Use 371 px per 300 cm, allowing two pixels at each tick and three at each bed contact. Round outwards. A second check counts dark pixels across the central 37 px and averages tied peak rows within four pixels of each pick. All agree within one pixel. This checks line placement conditional on the original choice of bed.

```python
import csv, math
import numpy as np
from PIL import Image, ImageDraw

m = Image.open('f4.png').crop((490, 360, 1840, 1690)).convert('RGB')
p = Image.open('f5.png').crop((310, 390, 1820, 1070)).convert('L')
overlay = m.copy()
pen = ImageDraw.Draw(overlay)
for r in csv.DictReader(open('ono.csv', encoding='utf-8')):
    name = r['Candidate']
    x, y = int(r['MapX']), int(r['MapY'])
    pen.ellipse((x-20,y-20,x+20,y+20), outline='red', width=2)
    pen.text((x+24,y-24), name, fill='red')
    m.crop((x-75,y-75,x+75,y+75)).save(name+'-site.png')
    if not r['LogX']:
        continue
    x, a, b = (int(r[k]) for k in ('LogX','TopY','BaseY'))
    D = b-a
    assert (300*(D-6)//375, math.ceil(300*(D+6)/367)) == (
        int(r['Lower_cm']), int(r['Upper_cm']))
    card = p.crop((x-70,0,x+70,510)).convert('RGB')
    card.save(name+'-raw.png')
    counts = (np.asarray(p)[:,x-18:x+19] < 128).sum(axis=1)
    for y, key in ((a,'RecheckTop'), (b,'RecheckBase')):
        z = counts[y-4:y+5]
        assert abs(np.flatnonzero(z == z.max()).mean()+y-4-float(r[key])) < .01
        ImageDraw.Draw(card).line((4,y,39,y), fill='red', width=2)
    card.save(name+'-marked.png')
overlay.save('locations.png')
```

## Search on 30 December 2026 UTC

CiNii searches included Spfa 小野 十勝平野, 十勝平野 西南部 小野 平川, Spfa1 広野 十勝 札内川, 中野 十勝 野川 火山灰, 支笏火山 噴火 堆積物, 支笏 降下 軽石 段丘 十勝 and Spfa1 海底 堆積物. [Coastal sampling](https://doi.org/10.14866/ajg.2024s.0_77) concerns 18 samples from three sites. The 20 m refers to terrace gravel. [Toyohira, Fujino](https://doi.org/10.18999/nagubc.1.92) describes a dated underlying horizon without a fall width in the abstract. The Nagoya full text timed out. The [additional chronology](https://doi.org/10.4157/grj.47.607) returned 503 on J-STAGE. Follow-up searches for Russia and the Sea of Okhotsk encountered CiNii 403 and OpenAlex 429. No further station could be resolved on that evidence.

## Effect on the reconstruction

Single predicts 35.56, 33.62, 25.54 and 29.80 cm at 04, 07, 09 and 10 respectively. The first lies just above the read interval, the next two below it and the last inside it. Adding all four changes Single from 354.35 to 354.09 km³, including 44.43 in the tail. Joint rises from 236.15 to 238.83 km³ with 218.43 unassigned. The 16 cm contour reaches 869 km east-southeast in Single and 346 km in Joint, formerly 868 and 344 km. Much of the offshore reach is extrapolation.

Omitting 04 and 07 together for possible reuse gives 354.22 km³ in Single and 237.79 in Joint. Extending all intervals by 5 cm at each end gives 354.03 and 238.42. Leaving the Tokyo coordinates untransformed gives 354.09 and 238.81. Removing all four recovers both earlier estimates.

The published Single block error for intervals drops from 0.395 across 128 to 0.389 across 132. On unchanged measurements using the revised folds for both editions, Single mean absolute log error rises from 0.648 to 0.650 by block (234) and from 1.671 to 1.676 distally (58). Joint rises from 0.685 to 0.693 by block and 2.058 to 2.083 distally.

[Case, scores and map](../../../eruptions/shikotsu-1/README.md)
