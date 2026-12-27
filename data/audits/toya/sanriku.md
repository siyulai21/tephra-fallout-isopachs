# Tōya airfall on the northern Sanriku coast and at Suzukawa

## The terrace logs

[Miyazaki and Ishimura (2018)](https://doi.org/10.5026/jgeography.127.735) locate the sections in Fig. 2, plot ash beds in Figs. 3–4 and identify the samples in Table 1. Preserve one undifferentiated distal bed per retained station. The glass data identify Tōya at eruption level. They do not resolve its individual pulses. The outcrop logs show brown soil above and below the ash, supporting complete local beds at 01, 08 and 10.

| Section | Primary evidence | Use |
|---|---|---|
| MI18-08 | pp. 745–746, 749. Hachinohe–Kuji expressway cut, Uge surface. Sample 51 (08-06) has 70.5% glass, n = 1.496–1.497. | About 10 cm of white fine ash 40 cm below 08-05 and 70 cm above 08-07. |
| MI18-10 | pp. 746–747, 749. Coastal exposure at Taneichi. Sample 68 (10-06) has 76% glass, n = 1.495–1.497. | About 10 cm of white fine ash 55 cm below 10-05 and 25 cm above the terrace deposits. |
| MI18-01 | p. 745, Fig. 4. Sample 09 (01-09) has 57.5% glass, n = 1.494–1.497. | 6–11 cm in brown soil below To-AP, above fine terrace sand. Read from the column. The 5 cm in the text describes 04-08 at a different site. |
| MI18-11 | pp. 739, 750–751, Fig. 4. 11-05, sample 73, has 28% glass, n = 1.495–1.497, and 33.5% lithic fragments. | Conditional maximum 14 cm for fallout retained in the logged ash immediately above sandy silt. The narrower column indicates a hand auger. Infer a partial constraint because part of the interval may be host sediment and the basal boundary may be mixed. |

At Loc. 11 the authors distinguish a bed in the cover from the underlying terrace. They describe no specific recovery loss at this site. The ceiling assumes retention in that interval with comparable packing. Export, truncation or auger loss would invalidate a ceiling on the original fall. Do not use the contact with sandstone below the terrace as the base of the ash.

**Log scale.** In the [source PDF](https://www.jstage.jst.go.jp/article/jgeography/127/6/127_127.735/_pdf) (SHA-256 `f0c544b1ef5beedeaf922f373711b0fdf28ec165afaf7a65f2ce67a1bcd0d465`), extract Fig. 4 using `pdfimages -f 7 -l 7 -png paper.pdf log`. On the 1750 × 1366 image, read downward from the upper left. The 0 and 10 m ticks are at y ≈ 129.5 and 1074.5. The unit is 1000/945 cm per pixel. At x = 146 the 01-09 contacts lie at y ≈ 952.5 and 960.5. Allow one pixel per contact for line thickness and rounding. The 6–10 pixel span converts to 6.35–10.58 cm, rounded outward. At x = 1514 the contacts of 11-05 are at y ≈ 618 and 628.5. The upper endpoint (10.5 + 2) × 1000/945 = 13.23 cm rounds up to 14. The black sample dots sit outside the bed.

An independent rendering of page 7 with Poppler `-scale-to 3400 -x 220 -y 409 -W 1950 -H 1250` gives 1058 pixels per 10 m. The corresponding spans at x = 147 and 1701 are about 9 and 11 pixels (8.5 and 10.4 cm). The 10-06 control near x = 1547 spans about 10.5 pixels, consistent with the printed 10 cm.

## Exclusions and identity

The nearest earlier station to 01, 08, 10 and 11 is T031, respectively about 5.3, 20.1, 32.2 and 35.5 km away. Even 10 and 11 are separated by about 3.7 km. Loc. 04, however, plots at 141.45435° E, 40.54197° N, about 225 m from T031 (Hachinohe, Mitarai-yama), inside mapping uncertainty. Keep T031 once. The 5 cm patch of 04-08 cannot establish a distinct section or a replacement for the older 10 cm record. The underlying 5 cm of 04-09 is ZP2.

Locs. 02, 03, 05 and 06 lack a measured Tōya bed. The 07-05 contacts at the terrace boundary are too close to bound confidently on this scale. At 09 the terrace glass peak has ambiguous stratigraphic placement in an auger sample. The two 09 map symbols mark the same site. At 12 the lens in the auger column gives no reliable bed extent or local maximum. Preserve these leads outside the survey.

## Station map replay

Render page 4 with `pdftoppm -f 4 -l 4 -scale-to 4350 -singlefile -x 260 -y 380 -W 2250 -H 3340 -png paper.pdf map`. Use crop pixels right and down. Panels share a scale. Paleoshoreline squares (2004, 888) and (2019, 980) in panel a match (82, 1630) and (97, 1722) in b. Loc. 09 at (1035, 2638) in b matches (1384, 1556) in c. Translate b by (1922, −742) and c by (1573, 340). Only the station centres provide locations. Thickness comes exclusively from the text and section logs.

The reference mosaic uses [GSI elevation tiles](https://maps.gsi.go.jp/development/ichiran.html) in Web Mercator. Save the 18 PNGs from `https://cyberjapandata.gsi.go.jp/xyz/dem_png/12/{x}/{y}.png` as `d{x}_{y}` for x = 3656–3657 with y = 1541–1543, 3658–3659 with 1542–1545, 3660 with 1543–1545 and 3661 with 1545. Their concatenated SHA-256 in filename order is `c07556ebab2077749aff5d55da61b52cbe73a4d378c17ba5862d83261157420e`.

The fitted similarity coefficients (a, b, c, d) are (0.336664707, 0.002569235, 51.47196, 145.07938). For 47 coastline picks the RMS and maximum distances to the land-mask boundary are 3.43 and 12.22 reference pixels, about 100 and 355 m. The 13 withheld picks give 1.94 and 3.81 pixels, about 56 and 111 m. These measure coast-normal alignment only. A station symbol spans about 230 m. Allow several hundred metres for a station, especially along the coast. The 08 centre is roughly 340 m east of the modern E45 centreline and the 10 and 11 symbols project near the foot of bluffs. Preserve the plotted positions without shifting them to roads or cliff tops.

```python
from pathlib import Path
import hashlib, math, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares

# Work in a directory containing just the 18 DEM tiles d3656_1541 etc.
g = np.full((1280, 1536), np.nan)
tiles = sorted(Path('.').glob('d3???_1???'))
assert len(tiles) == 18
print(hashlib.sha256(b''.join(t.read_bytes() for t in tiles)).hexdigest())
for tile in tiles:
    u, v = map(int, tile.name[1:].split('_'))
    x, y = (u - 3656)*256, (v - 1541)*256
    z = (np.asarray(Image.open(tile), dtype=float) @ [65536,256,1])/100
    z[z >= 83886.08] = np.nan  # void or negative, outside land mask
    g[y:y+256, x:x+256] = z
land = g > 0.001
sd = distance_transform_edt(land) - distance_transform_edt(~land)

# Coast picks and station centres in original crop pixels by panel.
pairs={
'a':[[1037,99],[1104,265],[1161,346],[1244,439],[1272,497],[1562,742],[1844,786],[1908,756],[1998,746],[2051,804],[2030,825]],
'b':[[132,1544],[110,1567],[136,1600],[244,1735],[360,1805],[382,1848],[452,1917],[472,1954],[567,2038],[585,2112],[692,2252],[736,2321],[820,2371],[871,2431],[902,2462],[948,2480],[1014,2509],[1067,2604],[1098,2671],[1152,2701]],
'c':[[1416,1548],[1446,1623],[1500,1648],[1520,1687],[1527,1714],[1560,1797],[1619,1793],[1654,1832],[1682,1910],[1701,2000],[1735,2073],[1752,2110],[1771,2156],[1848,2205],[1858,2247],[1902,2275],[1950,2322],[1989,2371],[1989,2422],[1967,2453],[1984,2511],[2011,2540],[2050,2550],[2097,2620],[2144,2651],[2131,2689],[2132,2778],[2153,2837],[2200,2915]]}
loc={'a':[(781,268),(789,316),(489,408),(945,762)],'b':[(254,1792),(761,2350),(852,2430),(788,2599),(1035,2638)],'c':[(1384,1556),(1972,2475),(2138,2811),(2198,2935)]}
off={'a':(0,0),'b':(1922,-742),'c':(1573,340)}
def transform(p, points):
    a, b, c, d = p
    x, y = points.T
    return np.array([x*a - y*b + c, y*a + x*b + d]).T

def residual(p, source):
    coords = transform(p, source).T[::-1] - .5
    return map_coordinates(sd, coords, order=1, cval=10)

coast = np.vstack([np.array(pairs[n]) + off[n] for n in 'abc'])
check = [1,4,8,12,16,19,24,27,33,39,44,47,56]
train = np.delete(coast, check, axis=0)
starts = [[.34,.003,47,137],[.338,.0032,49,140],[.336,.005,55,137],
          [.34,.005,46,132],[.35,.002,31,131]]
fits = [least_squares(residual, p, args=(train,), loss='soft_l1', f_scale=1.5)
        for p in starts]
p = min(fits, key=lambda q: q.cost).x
print(p)
for points in (train, coast[check]):
    r = residual(p, points)
    print(len(r), np.mean(r**2)**.5, max(abs(r)))
for n in 'abc':
    for x, y in transform(p, np.array(loc[n]) + off[n]):
        lon = 360*(3656 + x/256)/4096 - 180
        lat = math.degrees(math.atan(math.sinh(math.pi*(1 - 2*(1541 + y/256)/4096))))
        print(n, round(lon, 6), round(lat, 6))
```

## Suzukawa quarry

[Goto et al. (2018), pp. 198, 202 and 217, Table 1, Figs. 1, 4 and 10A](https://doi.org/10.5026/jgeography.127.191) explicitly measure **1 cm** of Unit 1 ashfall at Loc. 14. Keep that measurement once in a partial section. It supplies a minimum for all local airfall. The 1 m Tōya ignimbrite sequence includes current deposits. Exclude that package and the separate Kimobetsu and Shikotsu flows.

Use the [GSI district result](https://msearch.gsi.go.jp/address-search/AddressSearch?q=%E5%8C%97%E6%B5%B7%E9%81%93%E8%99%BB%E7%94%B0%E9%83%A1%E5%96%9C%E8%8C%82%E5%88%A5%E7%94%BA%E5%AD%97%E9%88%B4%E5%B7%9D) for 北海道虻田郡喜茂別町字鈴川 (140.992340° E, 42.765316° N). Check Fig. 1 at 2200 pixels on the long edge of PDF page 3. The 20 km scale spans about 229 pixels. Relative to [Loc. 3](kamikita.md#opening-ashfall) at (777, 912), this district lies about 10.0 km east and 26.9 km north, projecting near (892, 604). The two outcrop symbols around label 14 lie near (894, 596) and (906, 596), offsets of about 0.7 and 1.4 km. Allow roughly 2 km for this proxy. The paper gives a single Unit 1 measurement at 14 without identifying a separate value for each symbol. The closest earlier station, G18-03, is about 28.6 km away.

## Testing the two indirect constraints

For each check, drop one key from the [70-site reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/toya-pre-kamikita-reported.csv) and fit the reduced CSV with `tephra-isopachs fit` and `--model angular-reach+regional-flanks`. Minima enter at the floor. The upper limit remains censored. Folds regenerate for each survey. Scores are measured-bed mean log losses, lower is better.

| Sites retained | Median map km³ | Geographic | Quadrant | Outer |
|---|---:|---:|---:|---:|
| All 70 | 39.89 | 1.525 | 1.701 | 1.152 |
| Omit G18-14, quarry proxy | 40.84 | 1.466 | 1.609 | 1.135 |
| Omit MI18-11, auger ceiling | 40.29 | 1.547 | 1.696 | 1.151 |

The 1 cm quarry minimum has the larger effect. The median at that position is 7.15 cm. At MI18-11 it is 9.67 cm, within the 14 cm ceiling. Outer 95% coverage is 12/12 for each case, but quadrant coverage is 85%, down from 97.5% in the [65-site edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/toya-kamikita-reported.csv). Neither omission recovers that score. These are local diagnostics. Only the full survey supplies the published map.
