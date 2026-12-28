# The 12 cm Bunmei bed at Ōiwata

On 28 December 2026 we reopened the [earlier search](../Sakurajima-historical/bunmei/kagoshima.md) for soil profiles and excavations. Use **12 cm once at P3-L06**, retaining the station at 131.0527° E, 31.6934° N. The source match is inferred. Three checks support it.

## Which bed did the soil team measure?

[Inoue, Nagatomo and Takagi (1997)](https://doi.org/10.18920/pedologist.41.1_42), pp. 42–47, 49–51, Figs. 1–5 and Tables 1–2, describe a cumulative Andisol on the 160–180 m terrace at 大岩田 in Miyakonojō. Table 1 gives soil IA3 at 40–51 cm, pumice IC (sample 4) at 51–63 cm and humic IIA11 at 63–93 cm below the surface. The difference **63 − 51 = 12 cm** agrees with the written thickness of the yellow-brown pumice on p. 46. The samples taken elsewhere at 3–5 cm steps characterize mineralogy. Those steps do not define the bed.

The authors revisit the former An-ei identification. They compare the ferromagnetic minerals of sample 4 with the Nagasakibana reference samples A-7 to A-9 and assign IC to the AD 1471 Bunmei fall. Their shallow Tephra I is Taishō. The two soils and the single discrete, buried IC band support a complete local bed. Keep `undifferentiated_distal` and unknown pulse attribution. There is no basis for dividing IC into the Kurokami units. At Nagasakibana itself, p. 45 describes about 35 cm of **soil** separating An-ei and Bunmei. Fig. 3A leaves the P3 base open.

## Why does the compilation say 6 cm?

[Nishihara et al. (2022)](https://doi.org/10.3389/feart.2022.988373), [Table S3, B8:F8](../../sources/sakurajima-satsuma/nishihara-2022-tables.xlsx), list Inoue for P3, QGIS for position and WebPlotDigitizer on a column for thickness. The [map transcript](../../sources/sakurajima-historical/P3-literature.csv) and [numbered close-ups 05–06](../Sakurajima-historical/figures/P3-0.png) correctly preserve 12 cm at the northern diamond and **6 cm** at the southern diamond. On the [Inoue PDF](https://www.jstage.jst.go.jp/article/pedologist/41/1/41_KJ00007984631/_pdf/-char/ja), render PDF p. 4 with `pdftoppm -scale-to 2400` (1696 × 2400 px). Fig. 3 draws IC at about y = 504–521 against 0 and 1 m ticks at 377 and 664. Its graphic thickness is about 100 × 17 / 287 = 5.9 cm. This reproduces the southern label by the listed method. Prefer the two agreeing written records over the drawing.

## Which diamond corresponds to Ōiwata?

This check does not move either station. Render Fig. 1, PDF p. 2, using `pdftoppm -r 305 -x 770 -y 870 -W 1280 -H 1280`. Positions are in pixels from the upper left, right and down. The Ōiwata dot is at (631,812). The 0–1 km bar spans x = 239–396. On a [GSI standard map](https://maps.gsi.go.jp/#14/31.69301/131.05245/) mosaic of 5 × 5 tiles, NW tile 14/14154/6667, a pixel spans approximately 8.129 m at 31.7° N. Scale the scan by 0.78353 and translate by the mean offset from the first three pairs. Keep north up.

| Feature | Inoue crop | GSI mosaic | Mismatch |
|---|---|---|---:|
| Miyakonojō city hall | 769,346 | 702,373 | 48 m |
| Ōyodo junction | 649,400 | 617,415 | 26 m |
| Hagiwara bend | 859,626 | 781,591 | 23 m |
| Umekita bend, check | 557,721 | 546,674 | 72 m |
| Eastern tributary, check | 1073,648 | 944,602 | 60 m |

The transformed dot (599.7,737.6) gives about 131.05245° E, 31.69301° N, **50 m from L06** and **0.99 km from L05**. Allow more than 100 m for the symbol and manual picks. The positions, source list and reproduced graphic value together support L06. Keep L05 separate. An original station key could overturn the match. Test the original 6 cm reading as the alternative.

## Other sections checked

* [Yoshida (1980)](https://doi.org/10.4116/jaqua.19.99), pp. 99–101, Fig. 1 and Table 1. The 50 cm at Dakeno describes Xp. The older Sz-c convention lists Bp samples from Mobiki (2), Uto (11) and Dakeno (5). The text questions the age assignment. The schematic columns at 2 and 5 and the sample at 11 lack a secure modern P3 correlation here. No transfer from the Xp bed.
* [GSJ 737](https://www.gsj.jp/data/openfile/no0737/gsj_openfile_report_737.zip), 1A-01, N2, 前原和田. The [prefectural copy of report 181](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0181.pdf#page=23) resolves the previous catalogue block. Page 12 calls II the 1471 pumice sealing features in III. In Fig. 7, p. 14, the compiler's 7T section starts at Vb. A different trench, 8T, shows II below cultivated I. At the B34/B33 boundary the band is approximately 12–13 cm on the drawing. Render PDF p. 25 at 4200 px long side and rotate clockwise. Near x = 2035 the contacts are y ≈ 1499 and 1523 against 3 m at x = 681–1216. The band varies and pinches out along the cultivated contact. Keep this as a local remnant pending a preservation check and a reproducible, rights-cleared figure review. Do not assign it to 7T. Report 60 for 1A-02 lacks a linked PDF in the [prefectural list](https://www.jomon-no-mori.jp/bunkazai-center/list/). The Nara catalogue for [高田](https://doi.org/10.24484/sitereports.3975) still returned HTTP 429.
* At 桐木, [report 75, p. 12](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0075-1.pdf#page=25) describes about 40 cm where II survives. [Report 91, p. 16](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0091-1.pdf#page=16) gives an average of 50 cm for the Kiriki–Mimitori sequence. Both describe agricultural removal. Neither is a second reading tied to the specific column underlying GSJ 1A-06, N7. Keep the compiler's 25 cm and flag possible loss. No interval pooling these descriptions.
* Of the 23 proximal `P3_bulk` entries, three are [Table S2](../../sources/sakurajima-satsuma/nishihara-2022-tables.xlsx) I25, I26 and I29, and 20 are mapped literature stations. I26 remains a partial minimum. Nishihara's P3 description warns of interbedded current deposits on northern Kitadake without station-specific thickness corrections. Neither a map diamond nor the nearby outcrop columns identify an individual fall unit. Keep all 23 pulse assignments unknown. For [Hiramine et al. (2015)](https://doi.org/10.18940/kazan.60.2_167), the [J-STAGE PDF listed by JaLC](https://www.jstage.jst.go.jp/article/kazan/60/2/60_KJ00010006528/_pdf) returned HTTP 503. Their northern sections and the underlying station key remain leads.

The [GSJ archive and companion fingerprints](../Sakurajima-historical/matsumoto.md#source-fingerprints) matched on retrieval. SHA-256 of the other PDFs inspected here follows.

| PDF | SHA-256 |
|---|---|
| Inoue | `5ac4dea8d750de0a925c0dd39bcf90fe73a94e2506c825459f889bd1fc8c664f` |
| Yoshida | `5661540b533b3b23f01fb4d6235ec77dc0d47a1aadcf3aac096dc01e1b843726` |
| Nishihara | `b738cea561c0a5f72d149bcedd2963a85bde0691427399969695aac323a42f0e` |
| 181 | `03c1d965b3c66558ea816ed07c48b8a15f811dc99accd54d85e0efdc3e5b0a09` |
| 75, part 1 | `ad1160b83cac8f8148206fddf8459086e1e3cc270a77c59e9fc209af6e0853f2` |
| 91, part 1 | `300ec67883848de5d1ef24df58b3e390dd398e617485201a32af031fd7e7d2d0` |

## Effect of the measured width

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0da40736e8bf73a73e6bc0af6c7d543f88983109/data/inputs/sakurajima-bunmei-oiwata-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0da40736e8bf73a73e6bc0af6c7d543f88983109/data/inputs/sakurajima-bunmei-oiwata-fitting.csv) · [Phase register](../../inputs/sakurajima-bunmei-phases.csv) · [Edition hashes](../Sakurajima-historical/oiwata-provenance.json) · [Previous field audit](../Sakurajima-historical/bunmei/kagoshima.md)

The [primary volume](../../../eruptions/sakurajima-bunmei/README.md) rises from 0.68510 to 0.69619 km³. Geographic log loss changes from 1.724 to 1.716 and distal loss from 1.202 to 1.191. The extended-perimeter warning remains. Exploratory SPS refits at 385 radii and 1,440 angles give 0.69603 km³ at 12 cm, 0.68494 at 6 cm and 0.69092 without L06. The 12 cm choice follows the written observations regardless of fit. The proximal P3 bulk and distal beds do not separately identify a mappable pulse.
