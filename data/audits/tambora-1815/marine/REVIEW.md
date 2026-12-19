# Sources, first readings and comparison

[Findings](README.md) · [Station and section evidence](EVIDENCE.md)

17 December 2026 UTC. The [question](PLAN.md) was committed as `2a3556bbc0c7b9f4a8f1b6e98cd07954a1af8e4a` and the [depth test](DEPTH.md) as `75ca186e278b9d055479c116af9d2b1c6d16a5bb`. Motion, alternative encodings of position digits and the land section were exploratory follow-ups. This is an attribution study using shared evidence. No predictive validation, fit selection or revision of the registered field data was attempted.

## Editions

PDF hashes below identify the files read. Follow the public links in [the evidence record](EVIDENCE.md) to compare scans. For the inventory, the page number in the PDF viewer and the printed form identifier are more reliable together than OCR or search snippets. Check form type, leg, clock, sample depth, cable, correction, remarks and cast separately.

| Publication | Relevant pages or edition | SHA-256 |
|---|---|---|
| Snellius II inventory 2 (1987) | [362215](https://www.vliz.be/imisdocs/publications/ocrd/15/362215.pdf), printed 52 and 60 | `47f7a0bbbfd621f00073fbda4d11e73dada41906acb0eea96d40b9520b842c41` |
| Inventory 3A (1987) | [362217](https://www.vliz.be/imisdocs/publications/ocrd/17/362217.pdf), PDF 63, 65, 67, 338, 482 | `19c6efa3bbe5d305d90ffc7cf30525e4cb155c465a1f1654c70a237fdefcd25f` |
| Inventory 3B (1987) | [363171](https://www.vliz.be/imisdocs/publications/363171.pdf), PDF 82–83, 86, 261–262 | `ddcf088ac225e33cb5e67894f425457059916850b01d053ed815df1c77475dcb` |
| Tj. C. E. van Weering, Theme 1, cruises G1C, G2 and G6 (1986) | [362234](https://www.vliz.be/imisdocs/publications/362234.pdf), pp. 7–9, 13, 17–18 | `80d96ce5c564ad5757c2763af8b1390387a2e3bfc76384eff03256de1190dd32` |
| M. Karmini, *Paleontological analyses of the Sawu Basin, Lombok Basin and Argo Abyssal Plain* (1985) | PIT XIV, pp. 205, 207, 211, 214–215 | `9edda31b1d60581ac362d1409d816a4206bf82a4d48bffc6ed2a0ebf53e71796` |
| Kandlbauer, Carey and Sparks (2011) | VMSG Cambridge, PDF 65 | `849147596d4a3dff17836f29073054ed11e75dfdd78aa5de80fce5ed7436259e` |
| Degens and Buch (1989) | Netherlands Journal of Sea Research 24, 399–404 | `29b1cb0ebe45b33cae890b2fdd9100740a10f72fc773ac3e69899d9c5f2a40bb` |
| Sigurdsson and Carey (1989) | Bulletin of Volcanology 51, 243–270 | `ae0d35e2319292383bb26b27c5d50d84854116d834525217261648c907f8d18f` |

The Kuenen–Neeb and Kandlbauer–Sparks PDFs matched N1943 and KS2014 in the [existing register](../../../sources/tambora-1815/source-register.csv). For [Kandlbauer et al. 2013](https://doi.org/10.1007/s00445-013-0708-3) the accessible article sections, online Table 1 and figure captions were decisive. The table response read by the director hashed to `b2d41da4b05e426323ec32e19deba72b04efa71de9c9aa0675a9708695d1eecc`. Dynamic page bytes differ across visits. Compare the rows directly. We did not recover the full Methods, a keyed supplement or a loan ledger. Those sources may hold more information.

Searches included author and thesis catalogues, the [NIOZ series](https://imis.nioz.nl/imis.php?module=ref&refid=336549), VLIZ, PANGAEA, the Dutch Marine Science Portal, Indonesian proceedings and authorized literature holdings. Search terms included T83/T84, G6-85-5, Tyro, Snellius II, *Straat*, *verslag*, *Selat Makassar*, *Laut Flores*, *abu vulkanik*, *Cekungan Sumbawa* and Sarokaja/Sarokaya. General data searches missed records and split identifiers. Following form numbers from the expedition index succeeded. No separate G1A/B report emerged from the series examined. Follow the archive accession, position log or matching specimen rather than inferring absence from that search.

## Independent readings

Each reader used only the [assignment guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `d58405d997cc4577d3ee34569b709ee93193eb9b` inside the project. Readers used separate directories, wrote designs and saved answers without feedback or project results. The first three knew their keys and the target eruption. The first two received the 2013 DOI and could see that publication. Later shared links to expedition sources contained no proposed answer. Public search snippets can expose later interpretations. The director knew earlier work. Reading an interim T summary before its author finished appending sources did not change the assignment. The comparison below uses the completed return. No reader supplied a second field observation.

| Assignment and limits | First answer and subsequent check |
|---|---|
| T series, public records, 45 CPU seconds, 125 MB | Two recoveries at 27, two index matches at 42, a nearby candidate at 37. The 457 MB Part 3A exceeded this reader's allowance. The director recovered it once and verified that **T 84-42 is explicit on all three forms**. This establishes a station alias beyond the reader's evidence. Piston depths match at 42 and 37, but 37 also has a matching box. |
| G6.5, public records, 40 CPU seconds, 110 MB | Piston depth match and disputed coordinates. The reader separated the sharp contact from the possible turbidite. The director checked both printed tables, Karmini's station description, the two additional 3A forms and the 2013 intervals. Keep the conflict in box longitude and depth. |
| Snellius 174 against 175 and 179, public records, 50 CPU seconds, 150 MB | A discrete bed with an insecure date. The director checked the whole-sample rule, the tuff comparison, mineral table, cap and rate derivation. The thin cap supports preservation without dating the deposit. |
| Navigation critique, inventory 3B and public sources, 35 CPU seconds, 30 MB | Given both candidates and relevant forms after the pump lead. A spherical calculation gave 14.38 and 51.18 knots from the box label. WGS84 differs by less than 0.1 knot. Rechecked the pump digits, earlier label, endpoint and the station 30 counterexample. Removing the shared-location assumption weakens the inference. |
| TB-144/145, only Sigurdsson and Carey, 25 CPU seconds, 28 MB | Given both keys without the later table. Recovered 20 cm of F-5. The reader explored a larger subtotal by visual association. The director confirmed the printed units and rejected pooling unkeyed map symbols. The earliest layer could predate the target. |

Completed first-answer SHA-256 digests in table order follow. They distinguish the private returns from this public synthesis. The separate reader notes, access records, source files, OCR, page images and tentative visual associations stay outside the repository. Retrieval of the original notes depends on retained authorized storage. These digests cannot restore them. The edition links above support a new reading.

```text
4e959f018359e8ed297964985adc2dd5621158da73e5ad4262dfbe62016e53b2
ffa7a9a27b559b3ced5067120f0fc137c6c41632ff5af13a9442d97e015c9fda
b1d0bcaed1b3eb1c3407ca4436e8dece260bcdb5f1d04825fa14923d137d3352
1fa5633b27221b3ec506276c052c4f0025d9126a14337ae0304ce5b21c5e1319
7d8c5df128e363fb42160f2212d865700a925d60b0957c247b4ab5f19027c610
```

The two operator searches were extended to 05:44 UTC to inspect newly located reports. The five readings used about 38 minutes combined in parallel and sequential work. The largest file resolved both a repeated key and a depth match. For another expedition, locate the position index before dividing the station reads. It is cheaper to share a verified volume than to have each reader rediscover it. Only original analysis, factual comparisons, citations, code and the openly reusable NOAA windows are distributed here. No source pages, publisher figures or archive tables accompany them.
