# Southern Tokachi · Tōya in five terrace columns

[Nakamura & Hirakawa (2001), pp. 374–378, Figs. 1–2](https://doi.org/10.4116/jaqua.40.373) trace Tōya above older tephras on the terraces of Hiroo and Taiki. Their discussion on p. 378 identifies it as co-ignimbrite ash. At Nozuka Loc. 3, 93% glass with refractive index concentrated at 1.496–1.498 supports the correlation. [Nakamura et al. (2000), pp. 37–39, Figs. 3–4 and Table 1](https://doi.org/10.4116/jaqua.39.33) describe the well-sorted, very fine ash at Nozuka. These accounts support a co-ignimbrite origin without resolving the [competing source assignments](kamikita.md#alternative-correlations-for-the-widespread-ash) to Unit 2 or the Unit 5–6 package. Retain both possibilities in one row per locality. No distinct earlier phase is measured there.

## Which thicknesses are recoverable

Both articles give locations on a map and bed thicknesses in measured columns. The text and sample tables supply no numerical Tōya thicknesses at these stations. Fig. 2 of the 2001 paper gives a local scale and separate contacts. All four accepted records preserve cover and an underlying older horizon. Infer complete recovery of the visible deposit, conditional on local retention without vertical redistribution. The patches described below Tōya concern other tephras.

| Section | Evidence for the retained interval |
|---|---|
| NH01-02 · 札楽古 | The connected thin bed below Kt-6 and Aso-4 lies about 20 cm above 2-1, consistent with p. 375. The section extends through both contacts. Retain a conditional 9 cm ceiling. |
| NH01-03 · 野塚, lower terrace | Under the gravel, Kt-6 and Aso-4, the patterned Tōya band sits 20 cm above 3-1, as described on pp. 375–376. The **6 cm** measured there is 3-1. Use **5–13 cm** for Tōya. |
| NH01-04 · 野塚, higher terrace | A separate column on the older, 60 m surface. Ash overlies 4-1, described on p. 376 as patches 10–15 cm below Tōya. Exclude the lower patches and drift pumice. Use **6–14 cm**. |
| NH01-05 · 更生 | The thin bed is 3.2 m below the surface in the text. A break above the bed omits some cover. The 40 cm below it is the separation to 5-1. Use a conditional 9 cm ceiling for Tōya. |

**Cross-checks.** The 2001 paper explicitly links the Nozuka studies on pp. 376 and 378. Match 2000 Loc. 5 to 2001 Loc. 3 by the channel gravel over Kt-6 and the identified Nozuka sample on p. 378. Match Loc. 4 to 4 by the sequence through NzP. In 2000 Fig. 4, render leaf 5 at 5,800 px long edge and crop from (2040,620). With 0–3 m at y ≈ 106–712, the Tōya contacts at x = 1375, y = 1457.5–1477.5 and x = 1165, y = 972.5–994 scale to about 10 and 11 cm. These are checks on two exposures, without independent statistical weight. Do not use the leftmost general section as a third observation.

**Limits of interpretation.** The ash patterns cluster near 10 cm and may reflect rounding. Treat the patterned beds as drawn to scale given the checks above and the agreement of neighbouring measured contacts with the same ruler. The second account may reuse field measurements. Plotting uncertainty does not cover arbitrary drafting error. At Locs. 2 and 5 the legend explicitly distinguishes thin ash with two closely spaced lines. Assume the authors drew those beds at scale or enlarged them for visibility. The 9 cm upper bounds require that they did not reduce a thicker bed to that symbol. No positive lower endpoint follows. An omission test should drop each pair together.

## Reproducing Fig. 2

Render PDF leaf 4 with Poppler `pdftoppm -f 4 -l 4 -singlefile -scale-to 5800 -x 400 -y 770 -W 2730 -H 1200 -png`. All pixel coordinates increase right and down from the upper left. The 0 and 3 m ticks at x = 140 run from about 105 to 849. Allow four pixels per edge and tick for the ink width and rounding. For a contact separation d in pixels, round 300 × (d − 8) / 752 down and 300 × (d + 8) / 736 up to whole centimetres. Retain just the upper endpoint for thin rules.

| Loc. | x | Top y | Base y | Result in cm |
|---|---:|---:|---:|---|
| 2 | 730 | 1058.5 | 1070.5 | ≤9 |
| 3 | 1135 | 832.5 | 855.5 | 5–13 |
| 4 | 1570 | 950 | 975 | 6–14 |
| 5 | 2000 | 699.5 | 712.5 | ≤9 |

The independent controls 3-1 at x = 1135 (905.5–920.5) and 6-1 at x = 2435 (742.5–758) scale to about 6.0 and 6.3 cm against the 6 cm descriptions on pp. 376 and 378. The gap of 50 px from the base at Loc. 3 to 3-1 scales to 20.2 cm.

## Positions and duplicate checks

On leaf 3 at the same long edge use crop origin (400,670), width 1850 and height 2030. Register the 1:200,000 Hiroo sheet by its grid. The north arrow, 5 km bar of 346 px and the Tokachi river crossings locate the unlabeled meridians x ≈ 256, 1677 at 143°15′ and 143°30′ E and parallels y ≈ 498, 1774 at 42°30′ and 42°20′ N. Linearly interpolate on each axis. Assume Tokyo datum for this older sheet and transform EPSG:4301 to 4326 with GDAL. Allow about 0.5 km for marker size, datum and registration.

| Loc. | x, y | Longitude E | Latitude N |
|---|---|---:|---:|
| 2 | 107, 1874 | 143.2199 | 42.3228 |
| 3 | 861, 1572 | 143.3526 | 42.3623 |
| 4 | 795, 1566 | 143.3409 | 42.3631 |
| 5 | 1133, 717 | 143.4004 | 42.4740 |
| 6 | 1539, 364 | 143.4718 | 42.5201 |

Check against the [GSI standard map](https://maps.gsi.go.jp/#12/42.375/143.34/) at zoom 12 from the top left of tile 3676/1512. At the north–south highway crossings of the Nozuka and Toyoni rivers, (497,1567) and (565,1343) predict (590,751) and (625,635) against about (596,758) and (632,641). The 67 m spot height (811,1594) predicts (751,765) against (752,766). One GSI pixel spans about 28 m. Though only about 1 km apart, Locs. 3 and 4 occupy different terrace levels with distinct sections.

Loc. 1 records earlier beds in the fan succession. Bansei coast Loc. 6 lies about 1.2 km from T021 in the same Oikamanai coast area. Its patterned ash scales to about 10 cm, consistent with the existing dispersed-host ceiling. Without a clear distinction between the exposures retain T021 alone. Loc. 7 does not identify a Tōya thickness. T018 at Biraotori lies over 5 km from the Nozuka logs. The Tottabetsu glacial site T2 in the 2000 study allows redeposition on p. 40. Preserve it as an occurrence only.

The searches revisited the earlier Tokachi leads via 支笏, 洞爺, 野塚, Spfa-1 and the two DOI records. The cached public papers supplied the figures despite new J-STAGE requests returning HTTP 503. SHA-256 for the 2001 PDF is `bcfec4a3ce92f7f3fb89457feffac37dec271144f4dffd879469e23896539138`. For the 2000 PDF it is `d33df64f37d05d37da92d96b3e5ffa0db8813e197b5061f014da220cad6d46c8`.

## Inland Tokachi

The inland sites in Nakamura et al. (2000) have different numbers from the coastal sites in Nakamura & Hirakawa (2001). The earlier paper supplies a numbered map, a measured column for each site and a petrographic table. The table identifies the sampled units. It gives neither coordinates nor bed thickness. Use the individual columns in Fig. 4. Its schematic regional column and the glacial sections of Fig. 2 supply no additional bed.

* **Tōya, N00-03.** Loc. 3 is on a fan surface inland, about 18 km from T017. The authors explicitly put the red paleosol below Tōya at Loc. 3 on p. 42. Use the distinct fine glassy ash within brown soil above that horizon, below the much younger Spfa-1 and dune sand. The question mark concerns the deeper possible NzP. The identified Tōya layer has two drawn contacts. Infer complete local coverage without resolving individual pulses. Table 1 analyses Tōya at Loc. 5. It establishes no phase attribution here.
* **Spfa-1, N00-02.** Loc. 2 is on the east side of the mapped Satsunai channel. Table 1 and pp. 37–38 identify the sampled Spfa-1 as medium sand-sized ash fall with sponge and fibre glass (mode 1.502–1.503) and orthopyroxene (1.728–1.736). Use the upper bed resting on the separately correlated Kt-1, beneath brown soil and En-a. Both contacts and the continuing column support a complete local bed. They do not isolate a proximal eruptive phase. The closest existing station is Y00-108, about 4.4 km away with 49 cm. The symbol offsets and differing amounts support separate stations, though map uncertainty limits the distinction.
* **Spfa-1 repeats.** At Loc. 3 the 24 px bed directly under dune sand scales to 8–15 cm. Its position is within 1 km of S031. Retain only the existing <10 cm ceiling. At Nozuka, the higher surface at Loc. 4 matches S032 within about 250 m. Its 63.5 px bed supports about 31 cm, consistent with 30 cm in the point table. The narrow coastal belt of Loc. 5 contains S033 and A13. The latter two stations need not be the same face, but the 2000 map cannot separate another. Keep their source readings. The absence of an identified Spfa-1 at Loc. 1 supplies no numerical constraint.

**Reading the inland logs.** Use the same Fig. 4 crop and 606 px per 3 m as above. The 0 and 3 m tick centres are y = 106 and 712 at x = 96. Allow 3 px per contact and tick for these thinner lines. Round 300 × (d − 6) / 612 down and 300 × (d + 6) / 600 up to whole centimetres. Loc. 3 Tōya at x = 938 runs from y = 819.5 to 841.5, or **7–14 cm**. Loc. 2 Spfa-1 at x = 729 runs from 309.5 to 351.5, or **17–24 cm**. Kt-1 continues to 380. Reading the whole stacked symbol would add about 14 cm from the older eruption. These brackets assume the authors drew the contacts at scale.

**Position replay** On the same leaf, at 5,800 px long edge, take the Fig. 3 crop from (380,580), 1480 by 1470 px. Match the Obihiro symbol and four river mouths to the [GSI standard map](https://maps.gsi.go.jp/#10/42.640/143.257/) at zoom 10, mosaic origin at tile 918/376. Use the following picks, including the two smaller mouths checked against the better resolved Hiroo sheet.

| Control | Fig. 3 x, y | GSI x, y |
|---|---|---|
| Obihiro | 889, 147 | 337, 145 |
| Tokachi | 1440, 535 | 667, 368 |
| Rekifune | 1120, 966 | 491, 615 |
| Toyoni | 1066, 1067 | 461, 678 |
| Nozuka | 1042, 1135 | 443, 718 |

The least-squares similarity takes (x,y) to (0.580844x + 0.017055y − 178.882, −0.017055x + 0.580844y + 76.505). Allow about 3 km for generalization, channel mobility and possible symbol displacement. Control residuals are about 0.3–0.6 km. The 229 px bar gives 15 km against about 14.9 km on the fitted grid. Loc. 2 (734,518) gives 143.0863° E, 42.7018° N and Loc. 3 (945,622) gives 143.2571° E, 42.6444° N.

## Steered Phase Shapes check · 27 December 2026

The [published reconstruction](../../../eruptions/toya/README.md) uses one observation per accepted position and the terminal exponential. Omitting the new observations reproduces the preceding volume of **32.65048 km³**. With them it is **34.22559 km³**.

[Detail 10](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a3bd5d164ec05b123dfa44b267868143706c9d5f/eruptions/toya/observations/detail-10.png) locates all five sections. The medians for NH01-02 through NH01-05 and N00-03 are 7.16, 6.64, 6.68, 6.47 and 7.03 cm. All satisfy their bounds. Removing the two thin symbols gives 36.891 km³. Removing both Nozuka sections gives 32.075 km³. Widening each new range by 2 cm on either end and raising both ceilings to 11 cm gives 33.395 km³. These are sensitivity tests for symbol width and local concentration of evidence.

Measured negative log loss for geographic blocks, quadrants and the distal band, in that order, changes as follows.

1.450 → 1.469 · 1.562 → 1.558 · 0.919 → 0.933

Distal test membership compared with `a9e46673`. Added `T050`. The table gives the new scores by observation type and the nominal 95% interval coverage for measurements. Sample counts appear in parentheses.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.469 (50) | 96.0% | 0.461 (7) | 0.361 (9) | 1.516 (16) |
| Quadrants | 1.558 (50) | 97.5% | 0.483 (7) | 0.539 (9) | 1.690 (16) |
| Outer distance band | 0.933 (12) | 100.0% | 0.136 (1) | 0.473 (4) | 1.750 (4) |
