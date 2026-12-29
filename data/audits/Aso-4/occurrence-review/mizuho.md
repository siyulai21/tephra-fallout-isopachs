# Northern Hokkaido Aso-4 logs

**One new measurement at Kabuto-numa, 2 cm.** The [field row](mizuho.csv) comes from the primary section used to check a disputed 13 cm assignment at Mizuho. Those two localities are about 17 km apart.

## Kabuto-numa (兜沼), MIURA95-3

[Miura (1995)](https://tokyo-metro-u.repo.nii.ac.jp/records/2925), Geographical Reports of Tokyo Metropolitan University 30, pp. 133–145, Table 1 p. 136, explicitly lists Aso-4 at Loc. 3 as 2 in the thickness column (cm). The author repeats 2 cm in the text across pp. 142–143. The grey, very fine, well sorted ashfall contains bubble-wall glass with refractive index 1.508–1.510. Fig. 6 places it in the uppermost peat over Rs-Kb2 and beneath clay. Count one complete local bed, inferring preservation from the distinct band in the logged succession, its sorting and the report of ashfall. Peat compaction and local disturbance remain possible. The 27 cm Rs-Wn is higher in the section. No vent phase can be assigned.

[Yanagida & Shimizu (1992)](https://doi.org/10.4116/jaqua.31.37), pp. 37–39, Fig. 1, describe the west shore at the edge of a shallow valley incised into a terrace. Their disturbed pumice and radiocarbon sample positions are not independent Aso-4 measurements. Miura links the sections explicitly on p. 142 and revises the assignment. The Fig. 1 caption cites 1993, but the text and bibliography identify the 1992 paper. The nearest existing Aso-4 input, ASO-LEGACY-075 at Keihoku, lies about 21 km away and retains its own 2–7 cm range. The GSJ, Takarada and Rougier crosswalks have no duplicate Kabuto-numa row.

### Replaying the position

Neither report gives numeric section coordinates. Use only the numbered locality in [Fig. 1, p. 134](https://tokyo-metro-u.repo.nii.ac.jp/record/2925/files/20005-30-012.pdf#page=2). The four solid dots are 1 and 2 Hotoku (Rishiri reference sections), 3 Kabuto-numa and 4 Asajino (Spfa-1). Only 3 has an Aso-4 reading. Fig. 2 is a composite. The thickness comes entirely from Table 1 and the prose.

The repository PDF `20005-30-012.pdf` has SHA-256 `d126f993e6c61d3ef04e7583b46e22d46e3c8f4c53fa3aa5dabe465136179181`. Reproduce the private working view with Poppler 26.05.0 and `pdftoppm -f 2 -l 2 -scale-to 1500 -gray -png 20005-30-012.pdf out`. The full page is 514 × 725 pt, rotation 180° applied by the reader, no crop, 1064 × 1500 px. The map occupies x 183–918, y 206–637. Inspect x 438–460, y 350–381 for the solid dot below 3, west of the small lake. The source artwork has no confirmed redistribution license. Keep the map and detail local.

With origin at the top left, x eastward and y downward, the first pixel centre is (0.5, 0.5). Fit each ordinate separately by least squares on the printed frame ticks.

| Degrees | First tick (x, y) | Opposite tick (x, y) |
|---|---|---|
| 141 E | 207.5, 208 | 209.5, 633 |
| 142.5 E | 734.5, 210 | 743.5, 635 |
| 45.5 N | 184, 230.5 | 912.5, 235.5 |
| 45 N | 186, 482 | 916.5, 488 |

Longitude = 140.425877858 + 0.002827536074 x − 0.000036590921 y. Latitude = 45.954137310 + 0.000014962259 x − 0.001984297528 y. Loc. 3 at (445.5, 373.5) gives 141.6719 E, 45.2197 N. Inverting the rounded pair gives (445.51, 373.48). The largest fitted departures are 0.40 km east–west and 0.06 km north–south. Held-out 141.5 E ticks (380.5, 208.5), (387.5, 633) and 142 E ticks (558, 209), (565, 634) differ by at most 0.47 km. No independent latitude tick remains. The 5 px symbol spans about 1.1 km at 0.22 km/px. Retain the printed grid without a datum shift because the datum is unspecified. Use the decimals for replay only.

## Mizuho and other Itō sections

[Itō et al. (2000)](https://doi.org/10.4116/jaqua.39.199), pp. 200–203, Figs. 1 and 2A and Table 1, identify three Aso-4 sections. Each has bubble-wall glass. Only J2 has an explicit thickness in the follow-up study.

* **J2 Mizuho, Toyotomi (豊富町瑞穂).** The dune sand, Toya, Rs-Ac, lower clay, candidate Aso-4 and Rs-Kb succession matches [Ganzawa & Kubokita (2001)](https://doi.org/10.4116/jaqua.40.403), pp. 404–406, Fig. 2. GSJ LVI 5 v03 Tōya feature 59 provides an approximate cross-reference at 141.766307634 E, 45.086048104 N. The three adjacent Aso-4 samples (1)–(3) span **3 + 7 + 3 = 13 cm** from top to base, excluding overlying Rs-Kb and 70 cm of underlying clay. These are subdivisions of one reported bed. Red quartz luminescence also occurs in other tephras here. Itō gives glass indices 1.506–1.510 for J2 without separate assignments for those subdivisions.
* **Why exclude 13 cm.** [Sase, Hosono & Miura (2011)](https://doi.org/10.34596/hisbot.20.2_57), pp. 59–60, investigated Sarobetsu/Acharu, which they judged nearly coincident with J2. They found disturbed soil and no significant diagnostic glass or hornblende in thin pale soils under Rs-Ac and Rs-Kb1. They interpret Itō's Rs-Kb as Rs-Kb1 and put Aso-4 immediately **above Rs-Kb2** following Kabuto-numa. J2 places the ash **below Rs-Kb1**. The failed replication alone would be inconclusive at a neighbouring face. The opposing stratigraphy also prevents treating the measured stack as a secure Aso-4 thickness or bound. Reopen with horizon-specific glass chemistry from the logged face.
* **J3 Sakkuru (咲来).** The glass index is 1.507–1.511. Fig. 2A shows a lens in peat beneath gravel, without a numerical thickness, uniform contacts or a representative measuring point. Retain occurrence only. The drawn lens maximum cannot bound the original deposit.
* **J6 Tomamae (苫前).** The index is 1.506–1.509. The peat sequence with Aso-4 above Toya and Kc-Hb resembles Machida et al. (1985) 6d, already ASO-LEGACY-041 at 12 cm. The Tōya compilation separately locates Itō's Tomamae (T062) about 6 km from 6d. Keep this possible separate exposure unresolved. Neither that Tōya thickness nor the thin marker symbol in Fig. 2A establishes a new Aso-4 reading. A section tie to Yamada (1992) or the pollen study of [Ooi (1997)](https://doi.org/10.1016/S0034-6667(96)00052-8) could resolve it.

## Search record

On 29 December 2026, searches of CiNii and OpenAlex included 豊富町 瑞穂 テフラ, 瑞穂 Aso-4, 利尻 Aso-4, 咲来 テフラ, 苫前 花粉 更新世, “Mizuho” “Aso-4” Hokkaido, “Sakkuru” “Aso-4”, “Tomamae” “Aso-4” and Wankonosawa. No independent Sakkuru thickness emerged. [Ooi & Miura (2004)](https://doi.org/10.34596/hisbot.13.1_25), p. 26, describe Rs-Ac samples and cite the order above Rs-Kb. This led via CiNii to the Tokyo Metropolitan University copy of Miura and the numbered field section. The Ooi (1997) index record gave no open full text. Some later CiNii searches for 兜沼 returned HTTP 403.

PDF SHA-256 checks for Itō, Ganzawa & Kubokita, Sase et al., and Yanagida & Shimizu respectively are `58e99474ed74031c1bd473effac7daa2fca8c524e0503a342527b0cae151fc80`, `fb1b3b04d7590ff6a725f02579d1293a98e0a846e49ae7f55a804e505f009479`, `26faeefa76dc8ee46d1487ee3d3e6559b363bb2f65997dd9511e81794738f12f` and `a2935751b22c1dc984345af9fef05d4f9dcd5d72e7770c8509031645855f6a03`.

## Sensitivity of the section fits

Adding Kabuto-numa to the [Umagaeshi edition](umagaeshi.md) lowers the whole-section estimate from 618.54 to **616.98 km³**. Moving the approximate location to 141.658° E and 141.686° E at the same latitude gives 616.984 and 616.973 km³. The small effect of a kilometre of displacement does not resolve the much larger question of extrapolation. About 333 km³ lies beyond the join. The measurement stands independently of the proposed 13 cm correlation at Mizuho.

[Earlier sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/aso-4-phases.csv) · [Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/aso-4-umagaeshi-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/aso-4-umagaeshi-fitting.csv)
