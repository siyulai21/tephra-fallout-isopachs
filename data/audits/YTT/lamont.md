# Youngest Toba ash in Lamont piston cores

31 December 2026 · [28 splits with page numbers, URLs and hashes](lamont.csv) · [Reported](../../inputs/ytt-sonne-reported.csv) · [Fitting](../../inputs/ytt-sonne-fitting.csv) · [Phases](../../inputs/ytt-phases.csv) · [Receipt](chala-provenance.json)

Compare the [preceding edition](contacts353.md) at [e7df2b53](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e7df2b5302f7946dd6ae107fc810b2d3125948b9/data/audits/YTT) with the split descriptions preserved by NOAA. Start with all 28 named Vema and Robert D. Conrad piston cores in the [site ledger](second-review/sites.csv). Match VM to V, PC to piston and retain trigger weights only as navigation checks. There are still 111 regional constraints and 120 section records. X011 remains occurrence only. The log ledger supersedes its old southern position. Other ash in the same cores stays separate, including the flow-in at V19-153. No split description alone assigns a YTT eruptive pulse.

## Three positions with major discrepancies

Read the first-page headers at the links in the ledger. Compare [Ninkovich, Sparks & Ledbetter (1978), Fig. 1](https://doi.org/10.1007/BF02597228) via [registered markers](second-review/figures/piston-core-survey.json) and the [RC17](https://www.pangaea.de/expeditions/events/RC17?format=textfile) and [RC14](https://www.pangaea.de/expeditions/events/RC14?format=textfile) event lists. The following elevations are depths in metres from the GEBCO 2020 and ETOPO1 queries in the receipt. Both grids can incorporate ship tracks. Use them to detect gross mismatches, without fitting the position to bathymetry.

| Core and date | Decision | Depth at previous fix → split fix, GEBCO / ETOPO1 | Ship |
|---|---|---|---:|
| T038 RC17-128, 3 July 1974 | 2°56.6′ N, 80°06.8′ E. The register repeats RC17-127's 5.890° N. Fig. 1 gives about 2.92° N. Move 325.8 km south. | 61 / 88 → 4387 / 4410 | 4366 |
| T040 RC17-132, 9 July 1974 | 0°51.7′ N, 84°33.5′ E. The piston event uses S while the trigger, original split and plotted point all give N. Move 190.6 km north. | 4627 / 4571 → 4498 / 4530 | 4496 |
| X011 RC14-38, 27 March 1971 | 3°45.4′ N, 92°25.5′ E. The map also plots it north. Move 830.8 km north. Neither the 444–445 nor the disturbed 461–523 cm volcanic sand is uniquely tied to YTT. | 4859 / 4805 → 4206 / 4231 | 4199 |

Sixteen more fixes recover the printed minutes from rounded decimals. Divide minutes by 60 before applying the sign. Round once to eight decimal places. These 36–53 m WGS84 displacements restore the recorded coordinates without improving the original navigation. The other nine positions stand. At RC14-37 the log confirms the northern hemisphere and dates collection to 26 March 1971, three days after the register date. The two conflicting longitudes below remain as in the previous survey.

* T030 RC12-341. The corrected digit appears to read 90°35′ E. Keep 89.583° E from [RC12](https://www.pangaea.de/expeditions/events/RC12?format=textfile). The map places this station west of RC12-340 and both grids agree closely with its sounding of 2988 m at the retained position (2989 / 2990 m).
* P10 RC14-52. The log gives 100°38′ E. Keep 102.633° E from [Phua (2022)](https://hdl.handle.net/10356/169640), consistent with the register and neighbouring casts. The 5612 m sounding compares with 5616 / 5587 m here and 4965 / 5055 m at the printed longitude.

## Bed contacts and transfer limits

At three stations Fig. 1 gives a thickness differing from the single distinctive glass-rich bed between sharp contacts in the corresponding split. Use the envelope of the two readings for that same core. The differences could reflect handling or where the boundary was drawn. The alternatives are equally attributable only if the specialist reading and split describe the same bed. Test the figure alone and the split alone. Exclude the separate bleb below RC12-340.

| ID | Split depth in cm | Figure, cm | Adopted range, cm |
|---|---:|---:|---:|
| T031 | 315–332 | 12 | 12–17 |
| T035 | 184–188 | 3 | 3–4 |
| T038 | 200–207 | 9 | 7–9 |

**RC14-44, X010.** The [Lamont project description, p. 1](https://lamont.columbia.edu/sites/lamont.columbia.edu/files/content/Summer%20Interns%202025/Concatenated_National_Final.pdf) identifies younger Toba ash at this site and compares it with a thicker layer at RC14-37. It gives no depth. The [split, pp. 1–2](https://www.ngdc.noaa.gov/mgg/curator/data/robert_d._conrad/rc14/044/rc14_044pc_description.pdf) shows just one discrete bed dominated in its coarse fraction by acidic glass. It occupies 18–22 cm between marls and contains foraminifera. The other distinct ash at 149–150 cm contains basic glass and scoria, with similar zones at 156 and 172 cm. The enclosing thickness gives **≤4 cm** of retained YTT under this correlation, conditional on negligible export, mixing beyond the contacts and compaction. Treat 22 − 18 as capacity, without multiplying by the coarse fraction. Return to the earlier comparative 15 cm ceiling or omit the station if that inference fails.

[Phua's event assignments](second-review/README.md) remain decisive for the southern cores. P03 ends in sand at 499 cm with no lower contact. At P04 the original description changes lithology at 164 cm inside 152–169 cm. It offers no reason to choose between the later 15 and 17 cm readings. At P19 the tuff laminae are particularly common at 48–50 cm. Retain the specialist 2 cm reading and test that width as host capacity. At T004 compare 40 cm against 22 cm before the interbeds. At T039 compare the corrected 20 cm against the 15 cm continuous bed. The 39 unnamed negative markers remain [non-detections](second-review/figures/README.md). No searchable cruise key or individual detection threshold emerged from these logs.
