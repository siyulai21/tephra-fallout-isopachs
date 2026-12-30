# Village returns, station forms and field sections · 30 December 2026

## Evidence and checks specified before fitting

Compare the revised phase registers with [52ceffd1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/52ceffd1/data/inputs). Keep the same SPS settings and vents. One section contributes once to the local total, including time-limited readings as conditional minima. Preserve any disjoint components for Joint. No new observation comes from contour sampling.

* [Fuji, 1707](fuji-1707/village-returns.md). Add 30 village totals and 11 incomplete accounts. Test the 26 Suntō estimates as minima and as omissions. Omit Subashiri, the two wide envelopes at 37 and 69, and the first-day Kobune collector in separate trials.
* [Mount St. Helens, 1980](mount-st-helens-1980/COOP.md). Add 42 station depths including four interim readings. Test loss of the seven stations outside the previous reach, Melstone alone, Melstone with Laurel and Red Lodge, the Polson pair, Moses Lake, Moscow, records with inferred units and the four partial readings. Test Melstone and Moses Lake as conditional ceilings for local accumulation.
* [Hudson H1](hudson-h1/README.md). Add La Correntina and Terra Australis. Omit each corrected locality and separately revert all three positions. Test the 1 cm mixture at Túnel I as a ceiling. Neither peat compaction nor the ash percentage in a sediment sample gives a direct thickness correction.
* [Shikotsu](shikotsu-1/ishikari.md) and [Tōya](toya/ishikari.md). Test the alternative 150 and 40 cm minima at Genbu and Tomioka. Revert the two provisional Spfa-1 ties together. Withhold the Fumonke B-Tm lens because the enclosing peat gives no separate ash thickness.

For each eruption also omit all additions. Compare total volume, extrapolated tail and joint support. Use the revised spatial blocks and outer quarter for both editions by section ID, withholding all associated components. Score unchanged sections predicted in both editions by mean absolute natural log error, with bounds scored separately by distance outside their admissible set. Report published fold scores, coverage losses and extrapolation alongside matched results. Inspect all map scales for lobes outside the observations, contour breaks and local crowding. Do not tune to these results.

## Published results

[Inputs at d9067e47](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d9067e47/data/inputs) add **87 sections** and revise five others. The [master survey](../all-observations.csv) adds 83 rows, from 9,781 to 9,864. The four ongoing falls at St. Helens enter the section reconstruction as minima from the phase register. The three existing joint maps keep all their layers. No station or vent was removed.

Bulk volumes in km³ run from the previous edition to this one. The fitted tail is included in Single. Joint is a separate estimate.

| Eruption | Sections added / revised | Single | Single tail | Joint |
|---|---:|---:|---:|---:|
| [Fuji](../../eruptions/fuji-1707/README.md) | 41 / 0 | 0.332466 → 0.508050 | 0.089829 → 0.183055 | 1.880199 → 2.090629 |
| [St. Helens](../../eruptions/mount-st-helens-1980/README.md) | 42 / 0 | 1.166344 → 1.792870 | 0.068169 → 0.489182 | 1.149062 → 2.015819 |
| [Hudson H1](../../eruptions/hudson-h1/README.md) | 2 / 3 | 43.744401 → 43.429442 | 13.833732 → 14.061204 | – |
| [Shikotsu](../../eruptions/shikotsu-1/README.md) | 1 / 2 | 353.928249 → 353.922243 | 44.428724 → 44.412942 | 201.902449 → 201.020764 |
| [Tōya](../../eruptions/toya/README.md) | 1 / 0 | 32.561545 → 32.632081 | 7.289957 → 7.236185 | – |

## Prediction

Counts below are matched measured sections. Errors are mean absolute differences in natural log thickness at validation resolution (161, 240). Lower is better. Across the five eruptions, **Single improves on 603 blocked measurements (0.8752 → 0.8411) and 147 outer measurements (1.3645 → 1.1976)**. Most of the improvement comes from St. Helens. Joint improves on 429 blocked measurements (0.8914 → 0.8663) and 116 outer measurements (1.7820 → 1.5956). These pooled scores give larger surveys more weight.

| Eruption | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Fuji | 61 · 0.658 → 0.610 | 9 · 0.616 → 0.749 | 61 · 0.716 → 0.704 | 9 · 0.758 → 0.660 |
| St. Helens | 185 · 1.203 → 1.108 | 49 · 1.657 → 1.134 | 134 · 1.281 → 1.200 | 49 · 1.540 → 1.097 |
| Hudson H1 | 48 · 0.848 → 0.850 | 11 · 0.740 → 0.739 | – | – |
| Shikotsu | 234 · 0.639 → 0.639 | 58 · 1.675 → 1.674 | 234 · 0.714 → 0.718 | 58 · 2.146 → 2.162 |
| Tōya | 75 · 0.999 → 0.997 | 20 · 0.427 → 0.427 | – | – |

Matched bounds measure absolute log distance outside the admissible set, zero inside. Distal minima worsen in Single, particularly at Fuji (27 sections, 0.550 → 0.932).

| Constraint | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Minimum | 291 · 0.2878 → 0.2383 | 40 · 0.8300 → 1.0365 | 248 · 0.1913 → 0.1687 | 39 · 0.7337 → 0.7055 |
| Interval | 196 · 0.3955 → 0.3978 | 60 · 0.4666 → 0.4852 | 137 · 0.4120 → 0.4242 | 46 · 0.5223 → 0.5495 |
| Ceiling | 34 · 0.1584 → 0.1830 | 15 · 0.2899 → 0.2936 | 17 · 0.2995 → 0.3457 | 12 · 0.2984 → 0.3108 |

[Published Single](../../comparisons/principal-volumes.csv) and [Joint](../../comparisons/joint-scores.csv) use each edition's own measured test sets. St. Helens now tests 218 measurements in blocks and 67 in the outer quarter, up from 185 and 55. The larger set gives slightly worse Single block error despite improvement on matched observations.

| Eruption | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Fuji | 0.634 → 0.592 | 0.581 → 0.998 | 0.729 → 0.667 | 0.747 → 0.641 |
| St. Helens | 1.275 → 1.281 | 1.806 → 1.750 | 1.337 → 1.416 | 1.793 → 1.688 |
| Hudson H1 | 0.984 → 0.808 | 0.681 → 0.630 | – | – |
| Shikotsu | 0.653 → 0.648 | 1.675 → 1.674 | 0.724 → 0.727 | 2.146 → 2.162 |
| Tōya | 1.038 → 0.997 | 0.427 → 0.427 | – | – |

Single predicted all eligible whole-section tests. Five Shikotsu profiles and one Tōya profile still lack a whole-section bound. Joint at St. Helens scored 167/218 blocked measurements, 73/104 minima and 9/14 ranges, with no blocked package predictions for 21 ranges, one minimum and one measurement. Fuji Joint covered 326/386 blocked and 32/34 outer package measurements. Shikotsu covered 91/109 and 22/23, plus 16/21 blocked package minima and 2/3 ceilings. Missing predictions are absent from the means.

## Map checks and sensitivity

Each displayed level has one closed loop enclosing the vent. Entries run from thin to thick. Reach is the furthest WGS84 vertex in km and degrees clockwise from north. The three counts per level are thick measurements or minima outside, thin measurements inside, and incompatible intervals or upper limits on either side. These are in-sample diagnostics.

| Field | Levels (cm) | Reach / bearing | Conflicts by level |
|---|---|---|---|
| Fuji Single | 8, 16, 32, 64, 128, 256 | 71.1/89°, 55.2/88°, 36.8/88°, 24.1/87°, 14.5/86°, 4.9/85° | 4/0/0, 7/4/1, 12/4/1, 13/7/4, 16/2/7, 14/0/0 |
| Fuji Joint | 16, 32, 64, 128, 256 | 62.1/86°, 43.1/86°, 28.7/86°, 16.8/86°, 7.6/86° | 3/6/0, 3/10/2, 1/16/2, 9/10/5, 10/0/0 |
| St. Helens Single | 0.5, 1, 2, 4, 8 | 528.0/74°, 429.3/72°, 342.3/70°, 175.7/66°, 4.6/64° | 18/12/3, 24/12/2, 12/24/1, 8/14/1, 11/0/1 |
| St. Helens Joint | 0.5, 1, 2, 4, 8 | 533.9/74°, 434.6/72°, 346.6/70°, 182.4/67°, 29.1/64° | 16/14/3, 19/13/2, 11/24/1, 8/15/2, 3/1/0 |
| Hudson H1 Single | 1, 2, 4, 8, 16, 32 | 1964.8/160°, 1561.4/160°, 1207.7/160°, 692.6/160°, 116.7/161°, 57.9/160° | 0/0/0, 3/2/0, 5/6/0, 8/10/0, 2/0/0, 1/0/0 |
| Shikotsu Single | 16, 32, 64, 128, 256, 512 | 868.9/112°, 249.4/119°, 134.5/115°, 93.8/111°, 63.5/106°, 36.8/100° | 4/31/12, 17/21/51, 8/9/9, 10/12/1, 16/16/4, 7/1/0 |
| Shikotsu Joint | 16, 32, 64, 128, 256, 512, 1024 | 435.5/115°, 240.7/112°, 159.3/110°, 109.0/109°, 70.8/110°, 40.3/112°, 18.1/107° | 7/32/12, 4/37/47, 7/15/9, 2/16/1, 10/20/3, 7/2/0, 2/1/0 |
| Tōya Single | 4, 8, 16 | 481.1/184°, 354.8/185°, 175.8/189° | 0/3/1, 6/7/2, 15/7/7 |

Review of the full, regional and near-vent Atlas views with and without sites shows no broken total-field contours. Fuji and Shikotsu have crowded inner stations. St. Helens Joint adds a northwest shoulder to the main eastward track. Both fields leave most of the new Montana transect outside the displayed levels. Hudson and Tōya have little near-vent control. Their innermost lines largely fall outside the near-vent window. Isolated terrain features do not establish extra fallout peaks. The five phase downloads, 92 changed site popups and all master survey entries were checked against the registered tables and published section values.

**Fuji.** Single extends east across Kanagawa. The 256 cm contour encloses only one station. Fourteen measurements or minima at least that thick lie outside it. Subashiri averages 270 cm against 174 cm fitted. Joint extrapolates C and H offshore. Its tail alone contributes 1.707 of 2.091 km³. The first-day Kobune record constrains the eruption from below even though the fitted total is 15.1 cm. Removing it raises Single to 0.541. Omitting the Suntō returns gives 0.496 (Joint 2.325) and using them as minima gives 0.501 (Joint 2.312). Omitting Subashiri or the two discordant 37 and 69 returns gives 0.509 in each case. Omitting all 41 recovers 0.332.

**Mount St. Helens.** The seven beyond the old survey edge drive much of the increase. Without them Single gives 1.242, with a 0.102 tail. The outer join switches from extended to quarter perimeter across editions. The 0.5 cm line reaches only 528 km east-northeast and encloses 253/349 sites. At Melstone (46.6000° N, 107.8667° W, about 1,098 km) the observer estimated 1.27 cm over a day and a half. Single predicts 0.10 cm. Do not extrapolate that local depth along the whole axis. Omitting Melstone gives 1.535, or 1.396 with Laurel and Red Lodge omitted too. The 0.421 km³ increase in the tail accounts for two thirds of the Single change. Joint assigns 1.842 of 2.016 km³ to unresolved fallout.

Removing the Polson pair, Moses Lake, Moscow, inferred units or interim readings separately gives 1.776, 1.778, 1.789, 1.777 or 1.818 km³. The paired Polson predictions near 0.22 cm cannot reproduce a 1.27 cm floor and 0.0254 cm reading 5 km apart. Capping Melstone and Moses Lake as possible local accumulations gives 1.526. Omitting all station additions recovers 1.166. The weather forms do not identify an A3 depth.

**Hudson H1.** The two mires constrain the southeastern lobe. Predicted thicknesses of 5.08 and 5.28 cm compare with 5 and 4 cm at La Correntina and Terra Australis. The 1 cm line reaches nearly 1,965 km, well past the last field records. Without the new beds Single gives 43.865. Reverting the three positions gives 43.326. Omitting Mallín Casanova, La Misión or Túnel I gives 43.457, 43.354 or 44.988. At Túnel I the fit gives 4.78 cm against the apparent 1 cm ash-rich bed. A conditional 1 cm ceiling gives 42.865.

**Hokkaidō.** Shikotsu's east-southeast 16 cm line extends about twice as far in Single as in Joint. The provisional S130 tie remains a local misfit (25 cm against 353 cm). Reverting both provisional ties leaves both volumes unchanged at the precision shown. With Genbu at 150 cm Single gives 353.895 and Joint 201.677. Without it they give 353.928 and 201.902. Tōya's dominant axis runs south, away from Tomioka where Single predicts 16.5 cm against the 20 cm floor. A 40 cm floor gives 32.585 and omission gives 32.562. The [Fumonke trench](https://www.hp1039.jishin.go.jp/danso/Hokkaido5/7-3-2.htm) identifies B-Tm in Tm-Tr-T1. The approximately 20 cm depth describes the peat containing the lens. Its ash thickness and local continuity remain open.
