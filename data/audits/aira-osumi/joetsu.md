# Aira-Tn in Japanese marine, lake and peat cores

Review on 28 December 2026. The [ten stations](joetsu-at.csv) supply nine measurements and one conditional upper limit at MD01-2421. The sources identify AT, without assigning thickness to individual eruption phases. Each measured layer represents the complete visible local AT bed, inferred from its placement in a longer core with no reported loss across that bed. This inference allows submarine settling, compaction, lateral redistribution and small amounts of dispersed ash. It does not guarantee recovery of every component. The patchy Kashima record is partial. Leave the attribution among phases unknown.

## Jōetsu and Sado

[Nakamura et al. (2013), Tables 1 and 3, Figs. 2 and 3d, §5.4](https://doi.org/10.3720/japt.78.79) identify AT in six MD179 cores. Bubble-wall glass, sparse heavy minerals and glass compositions overlapping the AT field (79–80.5 wt% silica and 1.0–1.4 wt% FeO) support the correlations. The listed principal horizons have 20 analyses each except 3312 with 19. Read the thickness column in centimetres on pp. 82–83. The depth in centimetres below seafloor identifies the sample. Use [Kakuwa et al. (2013), pp. 98–103](https://doi.org/10.3720/japt.78.97) to check the depositional context independently.

| Map number and core | Sample and depth | Original evidence and decision |
| --- | --- | --- |
| 1 · 3299 | #10-035 at 1314 | **4 cm** fine sand. The starred #07-005 at 839 (6 cm mixed with mud) and #07-032 at 866 (4 cm spot) are potential redeposits. Kakuwa §3.3 and Fig. 3 show AT-bearing angular fragments above the intact sequence. Count only the deeper, unstarred AT. |
| 2 · 3313 | #06-001 at 754 | **6 cm** very fine sand, including brown glass. Near a section end. Kakuwa §3.10 and Fig. 7A describe a reference succession with unusually thin TL2–4 above AT. Possible loss there does not establish a cut through AT. |
| 3 · 3320 | #07-044 at 957.5 | **4 cm** very fine sand with brown glass and possible quartz, between Jo-2 and C. No mixing or disturbance flag. |
| 4 · 3308 | #10-041 at 1067 | Fine sand spot without a reported thickness. No calibrated detection threshold. |
| 5 · 3312 | #06-039 at 669 | **5 cm**, very fine sand in a rotated block. Kakuwa §3.9, Fig. 6 shows a generally orderly succession, but the local orientation and integrity of this block remain unclear. Keep outside the fit. |
| 6 · 3325 | #06-146.5 at 903.5 | **2.5 cm** very fine sand, strongly dominant bubble-wall glass. Associated ikaite, no disturbance flag. Between Jo-2 and S. |

The other Jōetsu cores in the survey (3296, 3301 and 3304) supply no additional AT thickness in Table 1. The CT account mentions AT at 3296, without a usable thickness. Neither other cruise markers nor gaps indicate zero deposition.

### Joining station positions

The original table and CT logs, the [existing station search](../../sources/shikotsu-1/README.md) including French and Japanese cruise registers, and additional station-name searches via CiNii and the connected paper library did not yield ship positions for these six horizons. The 3325 catalogue search was access-limited. Revisit the positions if a navigation log surfaces. Only position comes from plotted symbols. A second visual reading of station numbers and table entries by the same reviewer confirmed all six joins. In particular 3320 is the southeast dot of the pair with 3324C.

[Original Kakuwa Fig. 1B](../../sources/shikotsu-1/kakuwa-fig1b.png) · [Numbered stations 1–5](figures/joetsu-map.png) · [Unmarked enlargements and decisions](figures/joetsu-cards.png) · [Graticule](../../sources/shikotsu-1/md179-controls.csv) · [Navigation checks](../../sources/shikotsu-1/md179-position.csv)

Use the unrotated page 2 crop x 570–1060, y 180–810 on the 1697 × 2400 render. On both maps use continuous coordinates from the upper left, x right and y down. First pixel centre is (0.5, 0.5). The four longitude and three latitude ticks fit east longitude 137.88636299 + 0.00059683390x and north latitude 37.65047619 − 0.00047619048y. For 3313, (171.5, 289.5) gives 137.98872, 37.51262. The fit residuals are below one pixel. Independent ship positions for 3296, 3301 and 3304 differ by about 94, 94 and 102 m respectively. Pixels are roughly 53 m across. Allow about 0.5 km for the 8–10 pixel symbols and uncertain plotting. Treat both modern marine panels as geographic WGS84 approximations.

Station 6 appears separately off Sado on [Nakamura Fig. 1b, p. 80](https://doi.org/10.3720/japt.78.79). Use its sole hollow station symbol. The initial coarse position was 137.90° E, 38.21° N. In the crop below the graticule runs from 137°40′ through 138°20′ near x 413, 538 and 662, and from 38° through 37°20′ near y 231, 387 and 544. Using equal steps over this small region, the outer lines predict the middle lines within one pixel. A second reading at (498.5, 128) gives 138 + (498.5 − 537.5) / 373.5 = 137.896 and 38 + (231 − 128) / 469.5 = 38.219. The latitude is extrapolated. The difference of about 1.1 km from the retained initial position falls within the 17-pixel symbol at 220–230 m per pixel. The coarser Kakuwa Fig. 1A puts the same station near 137.97, 38.28, about 10 km away. Allow at least that uncertainty. There is no independent navigation check here.

<details>
<summary>Replay the numbered map and cards from the repository root, then inspect station 6 with an authorized copy</summary>

The first block uses Pillow 13 and only the already retained panel. The second uses PyMuPDF and the Nakamura PDF identified below. Its redistribution rights have not been established. Keep that panel and enlargements local.

```python
from pathlib import Path
from PIL import Image, ImageDraw

base = Path('data/audits/aira-osumi/figures')
src = Image.open('data/sources/shikotsu-1/kakuwa-fig1b.png').convert('RGB')
picks = [
    (269.5,435.5,'3299','4 cm, #10-035'),
    (171.5,289.5,'3313','6 cm, #06-001'),
    (219.5,121.5,'3320','4 cm, #07-044'),
    (306,210,'3308','spot, no thickness'),
    (423.5,246,'3312','5 cm, rotated block'),
]
out = src.copy()
cards = Image.new('RGB',(530,5*153),'white')
for n,(x,y,s,reading) in enumerate(picks,1):
    d = ImageDraw.Draw(out)
    ink = '#b21628' if n < 4 else '#004ea1'
    d.ellipse((x-7,y-7,x+7,y+7),outline=ink,width=2)
    dx = -1 if n == 1 else 1
    dy = 1 if n > 3 else -1
    d.line((x+dx*6,y+dy*6,x+dx*18,y+dy*18),fill=ink,width=2)
    d.text((x+dx*23-5,y+dy*23-10),str(n),font_size=17,fill=ink,stroke_width=2,stroke_fill='white')
    i,j = int(x),int(y)
    cut = src.crop((i-70,j-36,i+65,j+36)).resize((270,144),Image.Resampling.NEAREST)
    top = (n-1)*153
    cards.paste(cut,(0,top))
    ImageDraw.Draw(cards).multiline_text((281,top+14),
        f'{n}   MD179-{s}\nFig. 1B   ({x}, {y})\n{reading}\n'+
        ('Retained' if n < 4 else 'Excluded'),fill=ink,font_size=18,spacing=6)
out.save(base/'joetsu-map.png')
cards.save(base/'joetsu-cards.png')
```

```python
import fitz
pdf = fitz.open("MD179a.pdf")
page = pdf[1]
scale = 2000 / page.rect.height
pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
raw = Image.frombytes('L', (pix.width, pix.height), pix.samples)
assert raw.size == (1415, 2000)
panel = raw.crop((105,555,860,1260))
panel.save("sado-original.png")
panel.crop((450,75,606,202)).resize((624,508), Image.Resampling.NEAREST).save("sado-6.png")
marked = panel.convert('RGB')
pen = ImageDraw.Draw(marked)
pen.ellipse((486,115,510,140),outline='red',width=2)
pen.text((513,106),'6',fill='red',font_size=19)
marked.save("sado-numbered.png")
```
</details>

## Kashima offshore and the Pacific search

[Aoki, Irino and Oba (2008), pp. 392, 394, 399–400, Table 1](https://doi.org/10.4116/jaqua.47.391) give MD01-2421 at 36°01.4′ N, 141°46.8′ E, 2224 m water depth. AT-MD01-2421 is tephra 2, with low-index platy glass (1.498–1.502), matching alkalis and a similarity coefficient of 0.96. The narrower 1209.6–1212.1 cm table entry omits the upper patches in the written description at 1207.1–1212.1 cm. With white and brown pumiceous glass and scoria present, only a conditional **5 cm maximum** is supportable. Assume all locally preserved AT sits within the described interval, without significant loss and with comparable packing. The log corrects voids, leaves stretch uncorrected and reports the principal stretching in the upper 7–8 m. The AT horizon is deeper. If materially compressed or eroded, remove the bound. This is the same station as Aso-4 KASHIMA-2421 but a different bed.

[Aoki and Arai (2000), pp. 107–110, 113](https://doi.org/10.4116/jaqua.39.107) identify LM8 tephra 3 near 263 cm by low-index glass and stratigraphic position. It overlaps tephra 4. The 2.4 cm sampling increment and mixed samples do not bound a discrete primary ash bed.

## Five inland stations

* [Suzuki et al. (2016), pp. 3, 5, 7, 11, Figs. 3–4 and Tables 1–2](https://doi.org/10.4116/jaqua.55.1) locate AB-12-1 at 37°33′37.8″ N, 139°50′3.6″ E and AB-12-2 at 37°33′44.6″ N, 139°48′40.8″ E. Treat the 2012 coordinates as modern geographic. The two Aizu basin peat sequences about 2 km apart enclose massive, well-sorted white glassy ash with sharp contacts. Shard morphology, refractive indices and major elements identify AT. Both written thicknesses agree with the intervals, 14.68–14.72 m giving 4 cm and 17.00–17.05 m giving 5 cm. Loss below 26.82 m in the first hole falls outside AT. The separate nearby Nakaiwata hole adds no AT measurement.
* [Miyamoto, Yasuda and Kitagawa (1995), pp. 866, 869–870, Table 1](https://doi.org/10.5026/jgeography.104.6_865) give **10 cm** of yellow-brown platy bubble-wall ash NKM-2 with glass index 1.4987–1.5003. Prefer the explicit bed thickness to the 11 cm span of 17.56–17.67 m. The same distinction matters for K-Ah NKM-1 at 5.28–5.29 m. The text gives **1 mm = 0.1 cm** of light brown fine ash, index 1.5071–1.5135. The central drilling locality at 47 m elevation has minute-only coordinates 35°39′ N, 136°05′ E. Use [Ooi et al. (2004), p. 62](https://doi.org/10.34596/hisbot.12.2_61), 35°39′50″ N, 136°05′10″ E at 47 m, as the named moor proxy. Allow 1–2 km for position and datum. Their five pollen sequences sampled beneath AT give no independent bed depths here.
* [Matsushita and Maeda (1996), pp. 35–37, Figs. 1–2](https://doi.org/10.34596/hisbot.4.1_35) describe the central Fusedame Pond hand core of 24 May 1990. Unit D contains a distinct gray-white vitric bed at 495–502 cm, giving 7 cm. Glass index 1.498–1.500, mode 1.499, and trace minerals support AT. Exclude overlying secondary glass laminae and the two earlier exploratory machine borings. The printed 35°05′ N, 136°11′ E supplies a pond proxy within about 1–2 km.
* [Kumon and Inouchi (1990), pp. 171, 174, 176](https://soar-ir.repo.nii.ac.jp/records/11899) twice identify a 2.5 cm light gray glassy fine bed at 1021 cm with Nuka I and AT. Prefer this detailed account over the 2 cm acoustic summary. [Kumon et al. (2003), pp. 14–15, Figs. 1–2](https://doi.org/10.4116/jaqua.42.13) report 6.5 cm at 1017–1023.5 cm including the dilute tuffaceous silt detected by soft X-rays. The gap at 964–967 cm lies above AT. NJ88 at 36°49′35″ N, 138°12′59″ E in 28.9 m water depth lies 250 m south of Biwajima. This is distinct from the inland Furuma site about 2.2 km away.

For Fusedame and NJ88 infer Tokyo datum from survey vintage. Use the [existing conversion](PHASES.md) from Bessel geocentric coordinates by (−146.414, +507.337, +680.507 m) to WGS84. A modern original datum could shift the result by about 0.5 km. Decimal places in the ledger preserve calculations.

## SHA-256 of the inspected editions

| Item | Digest |
| --- | --- |
| joetsu-at.csv | `1fa3e50b664df8cdca24c3ba3f4a2792740170d0ce3b27686ef7ea01047dfae3` |
| Kakuwa panel B PNG | `66afa5e15aa93388245cdd4cb0d7421f5f91c57e0e5e748dd6739833cad37a79` |
| Nakamura et al. PDF | `0f494191b3740b10a871599ae0f1429a4739cc88392670b7008e151018242eab` |
| Kakuwa et al. PDF | `6a09f361a1ec0b9e69ffa40b3d891aa46b1541dedb984b07126f114cd7d16558` |
| Aoki, Irino and Oba PDF | `bd191b7b94198fb322f51ab6246f142afe443d897c865c69078de6361f5276d9` |
| Aoki and Arai PDF | `ccd949a108415c30c52aaf0de36d813ccdd09788070334a04e32c7dc39a1f90b` |
| Suzuki et al. PDF | `7aacd26a0f73ba843f2a247d8944f03fb8af6fa7e622ee767db37a3299d2f514` |
| Miyamoto et al. PDF | `f2e87437e35c5b921bd52fa5991e77b6a59ebd5ebcf857e404997152dea25d2f` |
| Ooi et al. PDF | `3298d31ed94dd24fa876cb4c077ff014f0b51018082aaefd652702ded87a5905` |
| Matsushita and Maeda PDF | `8c9e7ccb56bc6dcaa524dee4471073336d473742e0be8b3a6c69f2c33c50ae7f` |
| Kumon and Inouchi PDF | `49ac31bdcb6780e3692b93ebd8aaecf7f4dacd205344cf76aaa41b479e4813f2` |
| Kumon et al. PDF | `4fe8790650c38a16fb3d4f7e80397b13219ebb21e70493ccd66be3af9b2d7e48` |

## Sensitivity of this revision

The primary volume falls from 285.6 to 265.9 km³. Geographic holdout loss rises from 1.697 to 1.725. The joint estimate falls from 316.57 to 309.30 km³. On the diagnostic grid the new estimate is 265.85 km³ against 285.56 km³ previously. Omitting all five new marine entries gives 276.52 km³. Omitting only MD01-2421 gives 269.22 km³. Omitting MD179-3325, Fusedame and NKM-2 gives 264.91 km³. Substituting a conservative 6.5 cm host ceiling at NJ88 for the explicit AT measurement gives 263.48 km³. Marine preservation and the new geographic coverage both matter.

[Published map and holdouts](../../../eruptions/aira-osumi/README.md). Diagnostic refits use accelerated Steered Phase Shapes, 1,440 directions, 385 radii and the anchored segmented volume estimate. Compare these refits on their own grid. Lower holdout loss is better and the survey changes can alter the folds.
