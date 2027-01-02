# HP IV in Tokachi terrace logs

[Ono & Hirakawa (1974), pp. 38–43, Figs. 2–5 and Table 2](https://www.jstage.jst.go.jp/article/jaqua1957/13/2/13_2_35/_pdf/-char/ja#page=5) label the lower fall bed **HP IV**. Use the paired V pattern (key 5) and the specific ties in Fig. 3. Three cuts, 3, 6 and 8, have both contacts in weathered ash above the cracked lower loam. In 8 the HP I lens and dark band are higher. The legend distinguishes the underlying river gravel, and Table 2 reports no observed cryoturbation of HP IV. Infer local completeness conditional on survival. Neither the intervening loam nor the upper HP beds enter the thickness. No specific Tōya pulse is isolated.

## Correlation

Ono & Hirakawa, p. 41, report abundant fibrous glass in HP IV. The representative sample comes from the separate coastal Loc. 1. [Machida et al. (1987), pp. 130, 135–136](https://doi.org/10.4116/jaqua.26.2_129) list both southern HP IV and western Kpfa as regional names for Tōya. [Yoshinaga (1995), pp. 346–347, 351](https://doi.org/10.4116/jaqua.34.5_345) correlates HP IV to Tōya, including at Sakashita, and discusses primary deposition. [Nakamura et al. (2000), pp. 38–39](https://doi.org/10.4116/jaqua.39.33) explicitly equate Hiroo Pumice 4 with Tōya and distinguish the older Kc-Hb ash. Site-specific glass analyses are missing for the three cuts. Retain the authors’ HP IV ties conditionally.

The historical **Kpfa** code alone is ambiguous. [Yamaguchi et al. (2003), p. 46](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02059_2003_D.pdf#page=53) identify Kasugai's Kpfa just above the first peat at [Bansei](bansei.md) as Kc-Hb. That fossil locality lies about 14 km east of 3, in wetland sediments. Its peat succession and the modern distinction between the two ash beds give no reason to transfer that identification to the single HP IV in loam at 3. [Kosaka et al. (1979), §VII, Fig. 19](https://www.gsj.jp/data/openfile/no0775/02052_1979/index.html) report no Kpfa in the Taishō sheet, which covers the estimated positions of 6 and 8. The later survey gives no crosswalk to these particular cuts. Its district observation warrants an omission test on both western sites. None of the three readings relies on a bed labelled Kpfa, Op-3 or Hpfa.

## Reproducing the readings

Use the [numbered map](https://www.jstage.jst.go.jp/article/jaqua1957/13/2/13_2_35/_pdf/-char/ja#page=4), [map controls and datum conversion](../shikotsu-1/ono.md#position-check) and [district positions](../shikotsu-1/ono.csv) from the same logs. Allow 3–5 km. The page text, summary table and later correlations supply no separate local numeric value or surveyed position at these three stations. Table 2's 15–30 cm pools the survey area. Its Loc. 1 identifies the sample. The 8 drawing barely overlaps this regional range. Widening all three intervals to include that range or omitting the three together tests the reliance on the drawing.

In PyMuPDF render the original PDF page index 4 in grayscale at scale 3300 divided by page height in points. Crop x 310–1820, y 390–1960. Count right and down from the upper left, starting at zero. Inspect the full plate and the detail extending 70 px each side of each x and 65 px above and below each pair of contacts. The periodical retains the images. The metre ticks lie at approximately y 90, 214, 337, 461. Within five pixels of each contact pick, count intensities below 128 across x−17 through x+17 and average tied peak rows. For separation d use floor(300(d−6)/375) to ceil(300(d+6)/367) cm, allowing three pixels per contact and two per ruler tick. These limits describe graphical precision only.

| Fig. 3 | x | Top–base y | cm | Assessment |
|---|---:|---:|---:|---|
| 1 | 178 | 833–855.5 | 13–24 | Nozuka, within 0.7 km of both NH01-03 and -04. Possible repeat. Retain the two [later columns](tokachi.md). |
| 3 | 418 | 542–562 | 11–22 | OH74-03, west of Chūrui, 143.264752 E, 42.564891 N. Nearest prior N00-03 about 8.9 km north. |
| 4 | 535 | 610.5–626 | 7–18 | The line joins the HP IV base at 3. Same interval as [Y95-S](tokachi-loam.md) at Sakashita. Count once. |
| 6 | 772 | 549–565 | 8–18 | OH74-06, Satsunai valley, 143.110242 E, 42.723619 N. About 14 km north of Y95-K. |
| 8 | 1009 | 554–566 | 4–15 | OH74-08, Hirono, 143.036196 E, 42.782074 N. About 22 km from Y95-K and 9 km from 6. Different overlying succession. |

Columns 2, 5, 7 and 9–11 have no separately identified HP IV. The sketch crosses use a different numbering system. Fig. 4A, Loc. 1, has HP IV in the gravel sequence near T018. Contacts cannot be separated confidently at this scale. Fig. 4B repeats the Monbetsu type section Y95-M. Fig. 4C at Nakarakko and Fig. 9A at Nakanokawa may repeat Y95-NR and Y95-NK. The latter sketch is schematic, with displaced RP IV at this level discussed on p. 45. None supplies another independent width.

CiNii searches included 広尾パミス, 十勝 Kpfa, 十勝 洞爺 火山灰, 十勝 屈斜路羽幌 and 上札内 regional field leads. The GSJ Taishō, Chūrui, Nukanai and Tokachi-Ikeda texts gave no further named HP IV thickness. Revisit the western cuts if exposure-specific glass analyses or the original Kasugai et al. (1978) field ties become available.

### SHA-256

| Source | Digest |
|---|---|
| Ono & Hirakawa | `18c5e4d8b5ecf93424548013c5c15ccc3197f9b7f5f14242153a23d6ebe622fd` |
| Machida et al. | `ee04a5708a1c19bfbe759fc3baf1adbe2d98399f99bccd80e2f8b6eeeb8442d0` |
| Yoshinaga | `6869afe2923f421b847b8ca6585a50d55c057cd5b60887fc8413245ac345c629` |
| Nakamura et al. | `d33df64f37d05d37da92d96b3e5ffa0db8813e197b5061f014da220cad6d46c8` |
| Chūrui report | `54984876f302f61686fec1bdfb091276a1c54eded2d0745a158965d4e9514fdc` |
| Taishō HTML | `a77b2256795f7cf0976070fa26e9afac4506f090c057eb5f69c8405b8b85728b` |
