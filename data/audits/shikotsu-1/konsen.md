# Distal Spfa-1 on the Konsen Plateau

[Teuri and Kawajiri](northern-clay.md) · Two interpreted Spfa-1 intervals bring the survey to 438 sites and the register to 450 readings at 442 sections.

The [ledger](konsen.csv) adds **two local ceilings** and identifies **S202**. Each exposure supplies one constraint. As at [Konan and Miwa](PHASES.md), preserve the three alternatives for distal ash in [Nagahashi et al. (2018), pp. 66, 71](https://doi.org/10.4116/jaqua.57.65). Pumice fall, co-ignimbrite ash or both could supply these beds. This is our inference from the fine distal facies and the [Konsen discussion in Yamagata (2000), p. 448](https://juen.repo.nii.ac.jp/record/4757/files/kiyo19_2-04.pdf#page=4). Yamagata invokes preservation beneath KP-I or ash separated from Spfl to explain the unusually thick 6–10 cm regional occurrences and bubble-wall glass. None of the field reports resolves a specific A or B pulse or a terminal F increment.

![Three field positions and the Kikusui lens between two dark rules in the logged section](figures/konsen.png)

## N18-05 · Ōdaitō, 尾岱沼

[Nanayama et al. (2018), pp. 414, 426, Stop 5 and Fig. 16b](https://www.jstage.jst.go.jp/article/geosoc/124/6/124_2018.0013/_pdf#page=14) describe a pale pink to orange Spfa-1 bed in fine sand to silt about 4 m below the surface. The reported **最大 25 cm** is the maximum at this coastal exposure under Route 244. Use it as a local ceiling. The photograph and description place this distinct layer above peat dated by AMS to 46,466 ± 475 radiocarbon yr BP, below younger Mashu units. The guide assigns 41 ka to Spfa-1 by correlation. The older Kc-Hb occurs some 3 m farther down. The surrounding fluvial deposits may have concentrated ash. Infer complete local coverage conditional on retention, with no resolved component to add. Erosion across the entire exposure could invalidate the ceiling.

Both the itinerary and stop give 43°33′35.23″ N, 145°13′17.01″ E. Treat the coordinates as locating the cliff reach near Notsuke Junior High School. The guide's other eight stops and its references to offshore peat and the B-3 core supply no second measured Spfa-1 bed.

## Y10-04 · Kikusui, 菊水

[Yamamoto et al. (2010), Figs. 1–2, pp. 162–166, Table 1](https://www.gsj.jp/data/bulletin/61_05_02.pdf#page=2) locate the exposure at 43°31′44.7″ N, 145°6′20.2″ E. The pair is 6.84 km northeast of their Loc. 3, consistent with the 7 km description. The authors correlate a thin pink vitric lens in weakly stratified grey ash with Spfa-1 from the glass refractive index (mode 1.503), orthopyroxene, hornblende and position below KpI. Count only the striped lens. The 5 cm scoria and 53 cm unnamed three-part fall below it are separate. DHT113 dates charred material in soil below that older fall (36,080 ± 1,300 conventional radiocarbon yr BP, Table 2). It does not date the lens directly. No other keyed Spfa-1 appears at the remaining six survey localities, including Tokotan Loc. 5.

**Conditional ceiling, 10 cm.** The [Loc. 4 column, Fig. 2](https://www.gsj.jp/data/bulletin/61_05_02.pdf#page=3) gives the only scale found for this lens. Its local width need not represent a uniform bed. Treat the drawn span as bounding retained primary glass where locally concentrated, allowing for admixture. The section is partial because the authors isolate a lens and leave the surrounding ash unresolved. This assumption would fail with loss or a schematic symbol height. Compare omission and the looser 41 cm enclosing-ash ceiling.

Reproduce the [reading](figures/konsen.png) with the following crop of the original, origin upper left, zero-based pixels right and down.

```sh
pdftoppm -f 3 -l 3 -scale-to 7000 -x 2100 -y 2660 -W 1150 -H 1110 -png -singlefile 61_05_02.pdf loc4
```

At x = 190 the lens spans y = 209–228. The 2, 1 and 0 m ticks at right have y = 496, 763 and 1030.5. Allow 3 px per contact and 4 per end of the ruler for the blurred lines. Round 200 × (19 + 6)/(534.5 − 8) upward. The comparable calculation enclosing all grey ash, y = 144–244, gives 41 cm. As a scale check the unnamed package from about 277 to 411 spans 50 cm against the reported 53 cm. This agreement cannot validate the drawing of a thin lens. On 29 December 2026 a same-reader check counted pixels below grey 140 at x = 126–273 across each row. The upper rule has 148 dark pixels at 209–210 and the lower 147 at 228. The [graphic](figures/konsen.png) shows our counts, with the original log at GSJ.

## S202 · Tokotan, 床丹

[Miyata, Yamaguchi & Yazaki (1988), Kenebetsu, Fig. 5a–b, site 7, p. 17 and Plate IV.5](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02010_1988_D.pdf#page=23) describe 8–10 cm of fall ash in peat. [Igarashi et al. (1990), pp. 132–133, Figs. 1–3](https://www.jstage.jst.go.jp/article/jaqua1957/29/2/29_2_131/_pdf#page=2) report **T3, 8–10 cm** at Loc. 1, predominantly pumice-type glass with index 1.5024. Both reports and [GSJ feature 202](localities.csv) agree. Treat them as one section by position, thickness and host. Keep the GSJ coordinate. Its source key remains unverified. Loc. 1 has marked frost involutions in both T3 and adjacent peat. Both boundaries occur in a continuing log. Retain complete local coverage only assuming limited net redistribution and a representative measured span. Test omission. The underlying peats yielded 32,100 ± 240 and 35,800 ± 390 radiocarbon yr BP under the historical chronology. These young values caution against independent age confirmation. Loc. 2, about 1 km south, has strong flow deformation in loam without isolated primary thickness. Honbekkai Loc. 3 has redistributed ash without a secure Spfa-1 tie.

## Cross-checks and gaps · 29 December 2026

* With published positions treated as modern geographic coordinates, a WGS84 ellipsoid search over all 433 prior survey positions finds S202 nearest to both additions, 6.25 and 11.59 km away respectively. The printed seconds preserve the conversions. Allow reach-scale error and about 0.4 km extra if an older datum was used. On Kenebetsu Fig. 5b, site 7 falls just north of 43°30′ N near 145°15′ E. The 8–10 cm reading is specific to that site.
* [Kenebetsu Fig. 14a–b](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_02010_1988_D.pdf#page=20) has separate station numbering. Only **8, 9 and 11** have an explicit Spfa-1 tie line. Read the original stencil with `pdfimages -f 20 -l 20 -png gs.pdf log` and `convert log-000.png -negate -rotate 90 panel.png`. At x = 1089, 1236 and 1529 the y spans 809–819, 810–825 and 1124–1142 imply about 3.4, 5.1 and 6.1 cm against 293 px/m (749–1042). All fall below the 8–15 cm general account on p. 17, which warns of strong lateral variation from frost movement. At 11 the adjacent Nl-c alone spans about 53 cm against a stated maximum of 35. Preserve these three as occurrences pending field measurements that resolve the drawing scale and deformation. Do not distribute the regional interval. Izumikawa 5 supplies glass chemistry (Table 3, Plate IV.6) without a unique keyed span. No additional secure bed follows from 1–4, 6–7, 10, 12–15 or the KpI samples 16–17.
* GSJ, J-STAGE and indexed report searches combined Spfa-1, 支笏, 層厚, ボーリング, 根釧台地, 中春別, 床丹, 尾岱沼, 別海, 泥炭, Odaito and Konsen. The 2018 guide cites Okumura's 1999 excursion chapter, pp. 102–112. No independent local table surfaced for the same cliff. Searches for PS3, PE2 and PN2 identified [NRA](https://www.nra.go.jp/data/000256402.pdf#page=31) descriptions of proximal B facies and erosion. Direct report access returned 403. Seek section identities and original contacts before adding a thickness there.

| PDF | SHA-256 |
|---|---|
| Nanayama | `fa015cf213af96de3704c3a72a4ab08921836c619773f77da2c94ee7e75b06ad` |
| Yamamoto | `66cfc82356dda3645d9d4b276264ed44b580a66fe266689b29df82751b70b5dc` |
| Miyata | `549b577e951e73ee96162fa01b4daab423eafce7209f316e39bdadf1259cb4ac` |
| Igarashi | `74691a90320559fdd657410b4f230b6d5e78cf17dfb09a47a9d983522aaa2f4d` |
| Yamagata | `c888dcad260aa5e258764e9fa9e5ea190caa54473f39f7966315533399acc809` |

## Effect of the Konsen readings

The principal whole-section SPS fit gives **345.848 km³**. Removing N18-05 returns 345.808 km³. Removing S202 alone gives 345.589 km³. The Tokotan reading retains its 8–10 cm range. Its correlation affects the alternative joint reconstruction, which gives 210.554 km³ with all observations and 214.612 without S202. Keep that sensitivity separate from the uncertainty in whether the cliff preserves the whole local deposit.

Y10-04 remains in the register. A ceiling on one lens in a partial section gives no finite limit for the entire local fall. Omitting that row or changing the lens cap to the 41 cm host ceiling leaves both volumes unchanged to 0.001 km³. The rounded 10 cm ceiling is conditional on a scale reading and preservation, with no claim that the full host is ash. See also the [Taiki sections](taiki.md).

[Earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/shikotsu-1-phases.csv) · [Earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/shikotsu-1-taiki-reported.csv) · [Earlier fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3538e3d534efe2138a58b020ba664c491ab070e/data/inputs/shikotsu-1-taiki-fitting.csv)
