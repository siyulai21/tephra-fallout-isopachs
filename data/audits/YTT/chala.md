# Youngest Toba Tuff at Lake Chala

**T062 moves 574 m to the northeast.** The [reported survey](../../inputs/ytt-sonne-reported.csv) and [fitting survey](../../inputs/ytt-sonne-fitting.csv) retain 111 sites. The [phase register](../../inputs/ytt-phases.csv) retains 118 sections. Only the location and source detail at Lake Chala change. All eruption phases remain in scope, including early fallout and possible co-ignimbrite ash.

[Previous survey](sonne.md) · [Source and input checksums](chala-provenance.json) · [Earlier site decisions](second-review/sites.csv)

## From the glass layer to the drill hole

[Park et al. (2026), Results, Fig. 2 and Methods](https://doi.org/10.1126/sciadv.adv6851) identify **DCH-CHL16-1B-21H-2**, the section used for microscopy and micro-CT. [ICDP's DeepCHALLA public archive](https://www.icdp-online.org/projects/by-continent/africa/deepchalla-kenya/public-data/) resolves this identifier through three independent fields.

| Register | Link to the observation |
|---|---|
| [Holes](https://data.icdp-online.org/sites/challa/internal/5061-DeepCHALLA_HOLES.TXT) | Expedition 5061, site 1, hole B, DCH-1B, IGSN ICDP5061EH43001. Adopt **37.70403° E, 3.31676° S** at 87.65 m water depth. |
| [Hole B cores](https://data.icdp-online.org/sites/challa/internal/5061-DeepCHALLA_1_B_CORES.TXT) | Run 21H, IGSN ICDP5061EC9D001, on deck 11 November 2016. The drilled interval is 61.230–64.230 m. Recovery was 3.235 m. |
| [Hole B sections](https://data.icdp-online.org/sites/challa/internal/5061-DeepCHALLA_1_B_CORE_SECTIONS.TXT) | Section 2, ID 4781, recovered length 0.815 m, 61.955–62.770 m on the register scale. The 45.0–45.5 cm glass peak lies within the section. |

The former position, 37.70° E, 3.32° S, agrees after rounding. The [site row](https://data.icdp-online.org/sites/challa/internal/5061-DeepCHALLA_SITES.TXT) gives 37.704° E, 3.317° S. Park's general lake description gives 37.42° E, 3.19° S, 34.5 km away when read literally. The drill record resolves the discrepancy. The hole dictionary refers generically to hole A, but the six individual rows differ. A lies 1.1 m north of B, and C, D, E and Z lie within 19 m of B. The first B core log records repositioning from A and a 1.23 m vertical offset. The [driller reports](https://data.icdp-online.org/sites/challa/internal/5061-DeepCHALLA_1_B_DRILLER_REPORTS.TXT) for 11 November record 1–6 m barge motion. The last decimals preserve register precision. The datum is unspecified. Distances use WGS84.

[Baxter et al. (2023), Methods](https://doi.org/10.1038/s41586-023-06272-5) explain expansion on recovery and place DCH-67.55 at 67.55 m composite depth, equivalent to 62.36 m event-free depth. Use section identity across these depth scales. Park's two sharp margins enclose a roughly **0.3 mm** deposit. Keep 0.03 cm once as a complete local marker. The roughly 0.04 mm organic interruption provides no separate eruptive assignments or individual ash widths. The authors' rounded estimate stands. Exclude the overlying 2.5 cm shard tail attributed to wash-in or redistribution, the 0.5 cm sampling increment and the deeper 1 mm East African Rift tephra DCH-67.56. Neither a duplicate among the other five holes nor an independent fallout measurement in them follows from the composite sequence.

## Effect of the position change

At the earlier lake position the primary whole-section fit gives 1496.0833 km³. With the [revised inputs](../../../eruptions/ytt/README.md) it gives 1496.0788 km³, with 0.0144 cm predicted at the hole. Measured block and distal mean absolute log errors change by less than 0.0001 on 66 and five readings respectively. Omitting T062 gives 1539.4204 km³. The large effect of omitting an isolated distal station warrants more East African cores even though the shift within the lake has little effect.

## Other checks on 29 December 2026 UTC

Cross-matching the [field ledger](second-review/sites.csv) by cruise, station and gear against the PANGAEA event lists in the [checksum file](chala-provenance.json) gave 44 matches, including occurrences and comparisons.

* GeoB10038-4 is the SO184/1 gravity core. All 15 SO93/1–3 KL records match their published positions, including comparison and unresolved horizons N009, X004 and X005. Keep the existing SO93 bounds and exclusions.
* The 28 Vema and Conrad piston cores span V19, V24, V28, V29, RC12, RC14 and RC17. Match VM to V and exclude trigger weights. Of these, 22 positions agree exactly. P03, P04, P08, P10 and P11 agree to two decimal places. Keep Phua's finer digits. RC14-37 again conflicts in latitude sign. Retain the northern position from Schulz and Lamont in [T039](second-review/sites.csv). The named casts still support T038 and T040 over conflicting compiler locations.
* Crossref searches for “Youngest Toba Tuff Indian Ocean ash sediment core” and “abu tuf Toba termuda jatuhan pumis Sumatra” returned existing field leads and general accounts. Queries for “abu gunung berapi Toba Lenggong lapisan Malaysia”, “多巴火山灰 南海 末次冰期”, Narmada/Jurreru, AAS-V GC-02 and BC14/20/25 encountered rate limits at Crossref and OpenAlex. No additional contact log was recovered. Retain the [open Indian Basin leads](drill-holes.md).
* Cruise-name searches for MR05-03, MD161, BAR94 and RR0705 did not resolve new PANGAEA event files. JAMSTEC cruise links and the DataCite search for MD16-3522 did not yield positions. Retain the published records. The U1445 chapter was inaccessible on this pass. The [earlier Table T1 transcription](README.md) confirms N005 already uses hole B despite the older ledger's generic position note. Reopen these checks for a finer operator fix or a log tying additional contacts to the same eruption.
