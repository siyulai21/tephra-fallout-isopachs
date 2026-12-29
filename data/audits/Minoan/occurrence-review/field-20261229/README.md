# Five eastern Mediterranean and Black Sea core positions

See [the piston-core and grain-size review](../grain-modes.md) for the revised phase evidence. Separate the two Bayır beds and retain their summed 62 cm at D26-175. V10-58 remains a minimum.

29 December 2026 UTC · [Five station decisions](stations.csv) · [Input hashes](editions.csv)

The [reported survey](../../../../inputs/minoan-poseidon-reported.csv) and [replay](../../../../inputs/minoan-poseidon-fitting.csv) retain 168 sections. LC21 gains a more precise bed thickness. All five coordinates now match the named core records to the published station precision, including four cores shared with the [Campanian review](../../../Campanian-Ignimbrite/occurrence-review/README.md). These updates supersede the corresponding fields in the [locality inventory](../localities.csv). The [phase register](../../../../inputs/minoan-phases.csv) still contains 216 rows under 191 identifiers. No new components or sections enter. The [crosswalk](stations.csv) gives WGS84 geodesic offsets and checks the distance to the nearest other survey section.

## LC21, K23-060

[Satow et al. (2015), §3.1, pp. 100 and 108, Table 2](https://doi.org/10.1016/j.quascirev.2015.04.005) identify an archived core half recovered in 1995 by *Marion Dufresne* at 1,522 m. Their visible LC21 (0.940) extends from 0.940 to 0.716 m below the sea floor. The difference is **22.4 cm**, also their explicit thickness and [Duman row 121](../duman-crosswalk.csv). Replace the rounded 22 cm in [Karstens map entry 60](../karstens-crosswalk.csv). The bottom centimetre supplied glass analyses. The shallow cryptotephra at 0.01 m likely reflects redistribution of the same material. Count the visible bed once. Both contacts and the described preservation support complete local recovery, conditional on limited redistribution. Keep the phase undifferentiated since the basal sample does not resolve the entire layer.

[Lowe et al. (2012), Table S1](https://pure.royalholloway.ac.uk/ws/files/28974289/Lowe_2012_PNAS_SI.pdf#page=2) identify LC21 at 35°39′43″ N, 26°34′58″ E, 1,522 m. These round to Satow’s 35°40′ N, 26°35′ E. Divide minutes by 60 and seconds by 3,600. [GEBCO 2020](https://api.opentopodata.org/v1/gebco2020?locations=35.661944,26.582778%7C35.667,26.583) gives 1,515 m at the adopted position and 1,530 m at the old one. Both are plausible. The station table supplies the greater precision. The deeper Campanian marker at 4.925 m is separate.

## Three MAR03 piston cores

[Aksu et al. (2008), Supplementary Table 1](https://ars.els-cdn.com/content/image/1-s2.0-S0025322708001199-mmc1.pdf) lists uncorrected sampling depths. Resolve M03 and MAR03 using station numbers, lab codes and the [RESET tables](https://intchron.org/doi/10.1016/j.margeo.2008.04.004). Use four decimal places consistent with the station positions. The final digits in the IntChron export reflect numerical storage. The [Duman workbook crosswalk](../duman-crosswalk.csv) provides an independent transcription of these station positions.

| Section | Source and decision |
|---|---|
| K23-061 | [MAR03-24](https://intchron.org/public.php?record=reset/MAR03-24), 376 cm piston core at 549 m, Duman row 116. M03-24 Nx at 39 cm belongs to α. Retain 5 cm. The archive lists G2 at 351 cm for Yali. Use only this archive’s station metadata here. |
| K23-062 | [MAR03-25](https://intchron.org/public.php?record=reset/MAR03-25), 604 cm core at 494 m, Duman row 117. N3 is α at 20 cm, or 45 cm after adding the missing 25 cm at the core top. The sampled horizon lies below the loss. Retain 3 cm. N4 at 306/331 cm is Campanian. |
| K23-063 | MAR03-28, Duman row 113 at 39.017 N, 25.024667 E, consistent with the [existing station fix](../../../Campanian-Ignimbrite/occurrence-review/localities.csv) at 25.0247 E. No standalone RESET record returned on this check. A1 at 77 cm and A2 at 230 cm in the supplement carry β and γ. Neither measures Z-2. Keep the conditional 2 cm ceiling for the disseminated deposit under the earlier retention assumption. |

The five other Duman MAR03 rows describe two disseminated records at 27 and 3 and three catalogue absences at 2, 48 and 49. No quantified primary bed or detection threshold was recovered there. Preserve the earlier decisions.

## M72/5-25-GC1, K23-087

[Liu et al., PANGAEA.919406](https://doi.org/10.1594/PANGAEA.919406) tie 25-GC1 to event M72/5_628-1 on 29 May 2007 at 17:12 UTC, 418 m water depth. The event coordinates agree with Duman row 120 to the last published decimal. Use the deployment header only. The age model covers older sediment. The BSC_022 shard peak remains a conditional **≤1 cm** event on a retained compact lamina within the 21–22 cm sample. Duman’s nominal 0.1 cm does not establish a measured Z-2 bed. BSC_721 is an older visible CI layer.

## Search and receipts

Searches for “Σαντορίνη μινωική τέφρα πάχος πυρήνες Κρήτη”, “Santorini Minos külü tefra kalınlığında gölü Çeşme”, “LC21 22.4 Minoan”, “MAR03-28 Aksu”, “M72/5_628-1”, “Santorini ash lake Turkey” and “IODP 398 Minoan thickness” covered the Aegean, Anatolian lake records, Crete and the Black Sea. Searches returned the existing Letoon and POS513 studies, gross IODP units and the station links above. Core LC21 yielded a revised thickness. No additional independent fall bed was verified. Reopen for a local Z-2 contact at MAR03-28 or facies logs resolving the mixed IODP packages.

| Inspected file | SHA-256 |
|---|---|
| [Satow et al. PDF](https://pure.port.ac.uk/ws/files/9001911/1_s2.0_S027737911500147X_main.pdf) | `3bab31e572857cbe1f816a98f762a357c4ab7e11dd7d45e8efb719b1a90254b0` |
| Lowe et al. supplement | `5e7775f69b9d09fef0de04090d3ea4ce12fbc7146cef84bff3ac5f3aef216788` |
| Aksu et al. Table 1 supplement | `5799bf1f5f66c6b5d600992cc97a3dada7bb75c7824580364445c7d08341d71a` |
| PANGAEA.919406 TSV | `3d74d4033d8f0dbd78a60b9b1b8a79e9f43b318de6f9dee651b7f0221d4b7aaa` |
| RESET MAR03-24 JSON, including retrieval time | `850c814953388ca6b2272d4ac7d8e2cc784af7e67bdee4bc87b0585a57b38ffb` |
| RESET MAR03-25 JSON, including retrieval time | `bb0949854d4b0108cf6df297b27de3869331c66304c4d2708930f4ccb9f5351f` |

## Influence of the corrections

Holding the SPS method fixed, the whole-section volume changes from 32.1944 to 32.1950 km³. The joint estimate changes from 30.821 to 30.814 km³. Keeping the revised positions but rounding LC21 back to 22 cm gives 32.1943 km³. Omit LC21 alone for 32.161 km³ or the Black Sea core K23-087 alone for 31.431 km³. Removing the three MAR03 cores together gives 32.174 km³ whole and 31.932 km³ joint. These tests change one group at a time. The whole-section field gives 11.74 cm at LC21 and about 9.06 cm at MAR03-25 against 22.4 and 3 cm. Small volume changes can coexist with large local errors.

Measured holdout mean absolute log errors for 86 block and 35 distal measurements change from 0.8822 to 0.8826 and 0.9397 to 0.9406 respectively. The slight worsening supplies no reason to discard primary coordinates or re-round the bed.

[Earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b02ab7e47925a622d50e5742d7764fd60af48de/data/inputs/minoan-phases.csv) · [Earlier survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b02ab7e47925a622d50e5742d7764fd60af48de/data/inputs/minoan-poseidon-reported.csv) · [Earlier fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b02ab7e47925a622d50e5742d7764fd60af48de/data/inputs/minoan-poseidon-fitting.csv)
