# Aso-4 sample ties and Hokkaido exposures · 31 December 2026

[Station checks](machida-stations.csv) · [Survey](../../../inputs/aso-4-u1436-reported.csv) · [Sources and hashes](u1436-provenance.json) · [Earlier decisions](jaqua-field-guide.csv)

## Matching the original measurements

[Machida, Arai & Momose (1985), Table 1, pp. 52–53](https://doi.org/10.18940/kazanc.30.2_49) identifies 20 accepted land samples by field code and 12 accepted cores by subbottom interval. The ledger preserves the printed degrees and decimal minutes, with the hemisphere in the column heading. For each station check the locality code, sample or depth and thickness against [Takarada & Hoshizumi (2020), Table S2](https://doi.org/10.3389/feart.2020.00170.s002), using the numbered entry in column B, three below the worksheet row number. [Workbook](../Takarada2020-TableS2.xlsx) · [All 71 S2 dispositions](takarada-crosswalk.csv)

The incoming survey rounded these S2 positions to 0.001°. Restore S2 to six decimal places for reproducibility. The changes are **17–63 m** on WGS84, smaller than the 0.1′ reporting step of about 185 m north–south. S2 warns of mixed datums. As a check on station identity, write the printed latitude and longitude in degrees as φ and λ. Adding −0.00010695φ + 0.000017464λ + 0.0046017 to φ and −0.000046038φ − 0.000083043λ + 0.010040 to λ approximates a Tokyo datum shift. All 32 results agree with S2 to within 15 m. Use S2 directly. The comparison cannot establish the navigation datum of each cruise. Allow several hundred metres and larger errors where the named reach or historical fix is uncertain.

* Keep the tentative assignments at 2a, 2d and 2i. [The 2b revision](PHASES.md) stands. Table 1 lists flow deposits at 1a–d, 2f–h, possible flows at 2c and 3a–c, and 350 cm of mixed flow and fall at 2e (錦町無田原, 32°11.6′ N, 130°47.2′ E). No isolated fallout depth follows there.
* Preserve the parenthesized estimate at 4e, the 4 cm minimum at [5a](PHASES.md), and the printed **<10 cm** at 5b despite the S2 shorthand. Samples 6a and 6g have patchy local widths in Fig. 6. Treat these as local readings conditional on preservation. Test omission because either erosion or concentration is possible. Leave the competing WS-16-1 latitude for 6i in the field guide crosswalk.
* All 12 depth differences reproduce the registered thicknesses. For P129 the start at 493.5 cm supersedes the conflicting earlier 483.5 cm only for this reading. Keep KH79-3-C3 at 855 cm as an occurrence. At KH76-2-7 exclude the deeper K-Tz bed. [Original comparisons](PHASES.md)
* Retain 3d–f, 4a, 4f–h and 5c as occurrences. Fig. 3 links 4f–g by horizon. At Mitateyama, 5c, the question mark in S2 resolves to a trace (83.5-14, Table 1 and p. 63). The 0.3 mm column measures grains. Tōya lies 0.5–1 m below. Neither gives an ash thickness. See the [remaining inventory](archive-pacific.json).

## Three additional local constraints

In the [1996 Japanese inventory](https://quaternary.jp/links/books/inventory_of_quaternary_outcrops/) compare the descriptions and scaled logs with the early sections and the [Tōya audit](../../toya/outcrops.md). Each linked image shows the full log. Pixel coordinates start at top left. Read the span d between the two contact centres in the stated x strip, using a ruler of L cm over r pixels. Allow 1.5 px per edge and 1 px per scale tick. Round L(d−3)/(r+2) down and L(d+3)/(r−2) up. The two diffuse or trace horizons use only the latter endpoint, conditional on an intact local horizon and no material vertical compression or schematic narrowing.

| Site and full column | x | y top–base | Ruler, y | Evidence used |
|---|---:|---:|---|---|
| [HK-18](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p139_237.png) | 78–128 | 551–561 | 100 cm, 218–378 | 4–9 cm |
| [WS-13-2](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p71_108.png) | 632–676 | 380–385 | 500 cm, 22–279 | ≤16 cm |
| [WS-16-3](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p85_136.png) | 295–320 | 988–993 | 200 cm, 679–902 | ≤8 cm |

**Takushin.** [Machida, HK-18, p. 118](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-18) identifies vivid orange ash immediately below Kt-6. Kt-8 is separate below. Involutions concern higher strata. The June 1994 road cut in Chūrui is 7.6 km from the 1984 Taiki sample 84.6-6. The stated substitute at Takuhoku is 2.6 km east of the cut. Neither substitute nor the older wall supplied this interval. Use [S067's road position](../../shikotsu-1/outcrops.md#position-checks), uncertainty about 0.5 km. This supersedes the possible repeat in the older ledger.

**Tateyama.** [Yamagata & Machida, WS-13-2, p. 50](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-13-2) log an inconspicuous ash band below Nj-Dt above the Tōya flow at the Route 37 exposure. The thin band may contain soil. Use the right column only. The 12 m sketch shows the wider outcrop. Correlate with the trace at 6b, sample 80.9, Fig. 6, using S2 no. 56 as the area position. The younger B-Tm occurrence in humus and Spfl higher in this section are distinct.

**Karumai.** [Yamagata, WS-16-3, p. 64](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-16-3) identifies orange fine ash below Kt-6 above peat and Kt-8. Exclude both pumice falls. Use the upper limit for this exposure, with 6c (83.9-21, Fig. 6, S2 no. 57) as the locality tie. Both trace localities retain about 0.5 km position uncertainty. The Tōya symbol at Karumai scales to 12 cm against a 30 cm table value at the named locality. Different walls and graphic simplification are both possible. Drop both Aso-4 ceilings in sensitivity checks. Neither trace alone defines a limit. [Shikotsu above Kt-1](../../shikotsu-1/outcrops.md#karumai-and-shoro)

**Shōro.** WS-6-1 and sample 84.6-2 at 6g describe the same 1984 locality. The latitude in WS-6-1 is one degree too far north for Shiranuka. Correcting the degree gives 42°59′30″ N, 144°10′05″ E, within 25 m of Table 1 before datum adjustment. The quarry map and Aso-4 above Kc-4 agree. Retain one 5 cm observation. Searches included the field guide IDs, 庶路, 拓進, 軽舞, 見立山, local GSJ registers and original station tables. Seek separate wall logs for the trace sites, especially Karumai.
