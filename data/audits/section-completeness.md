# Local fallout coverage across the catalogue

The first [section register](../inputs/section-completeness.csv) covers 6,288 section keys and 8,578 linked readings in the 47 cases at `67272614`. Of those keys, **694 are complete, 2,515 partial and 3,079 unknown**. These are decisions from the existing source registers and case audits. They do not represent 6,288 independently verified intact outcrops.

Use the [field standard](../../docs/NEW_ERUPTION.md#section-completeness) and [joint treatment](../../docs/methods/section-completeness.md). The 23 phase tables use physical section IDs. The other 24 surveys use one provisional key per reported evidence ID pending phase work. Omit the six Aso pseudo rows. Never append the signed or expanded total to the corresponding phase observations. Keep the original CSVs and their checksums intact.

## Evidence used for complete sections

Follow `Input` and `EvidenceIDs` to the original source references and units in the [accepted files](../inputs/README.md). The register records the reason for each decision. Each row below counts distinct sections once.

| Sections | Evidence and decision |
|---:|---|
| 479 | Existing `ALL` / `cumulative_all` measurements and ranges. Keep a reported lower limit as a minimum and a ceiling as an upper bound. Neither limit by itself demonstrates intact preservation. |
| 112 | [Oldoinyo Lengai](oldoinyo-lengai-2007/README.md). Stadlin Table A.1 retained stacks, excluding the logs with open bases or other documented losses. Sum both endpoints of disjoint beds without correlating by ordinal. The 19 intact single beds and OL-S are already in the first row. |
| 36 | [Pollena](vesuvius-pollena-472/README.md). Di Vito columns E and F together with M = N. ID 101 lacks the preservation check. Treat flagged erosion and single units as partial. |
| 30 | [Veiðivötn](veidivotn-1477/README.md). Payet–Clerc Table S.1 whole deposits, excluding the five minima. |
| 12 | [Aira](aira-osumi/PHASES.md). Ten Kawai and Miyake columns with AT1, AT3 and AT4 plus the two co-logged opening and later packages at Uwa and WB3. Omit reworking, AT2 current veneers and intervening clay. At WB3 the 0.5 cm opening ceiling and 11.5 cm later bed give 11.5–12 cm. |
| 8 | [St Vincent](soufriere-st-vincent-2021/AIRFALL.md). Co-registered components agree exactly with Cole Fig. 10e totals at S1 6, 9, 21, 33, 38, 51, 55 and 68. Sites 9 and 38 already span the four model units. At 55 the two observed depths of 10 and 1.5 cm account for all 115 mm. No residual bed was inferred at sites with discrepancies. |
| 8 | [Millennium eruption](B-Tm/two-phase/README.md). Seven paired P1 and P2 logs without minima and the 26 cm DFH-6 section, layers 3 and 4. Keep its conditional P2 attribution. The locality range at YLW is still P2 with uncertain section coverage. |
| 7 | [Kelud](kelud-2014/README.md). Maeno Fig. 6 at M334, M330, M207, M205 and M220, and Goode Fig. 4 at T1 and F3. M220 records B to the surface. GT1 retains 4.5–5.5 cm. Omit density currents. |
| 1 | [Fuji](fuji-hoei-revision/whole-check/READINGS.md). At DND, all 17 layers give 502 cm as in Miyaji Table 2. Leave SBS03 unresolved because four unit readings conflict with the Magill supplement. |
| 1 | [Vesuvius 1631](vesuvius-1631/README.md). Niihori’s North Wall includes the basal beds. Keep the 20 Di Vito I/J pairs unknown for preservation because M refers to Pollena alone. |

## Partial and unresolved sections

Use a documented subset, loss, early measurement or retained minimum in the source or expanded survey to identify partial coverage. Examples include [Tambora](tambora-1815/sequence/README.md) numbered map units, [Novarupta](novarupta-1912/LAYERS.md) K192 and PP67, individual Spurr falls, Kikai unit A and Cordón Caulle unit I. Keep the measured bed qualifiers. At a single locality two independently mapped spots can have separate section keys. A shared proxy coordinate is insufficient to pool them.

Leave unverified preservation, disputed contacts, ambiguous alternative totals and undivided distal occurrences unknown. Revisit these keys against the original logs during expansion. The [coverage test](../../tests/test_sections.py) compares each active key with all of its contributing IDs and rejects missing, repeated and stale decisions. The original published single-field inputs and products are unchanged.

## Exploratory check on St Vincent

Withhold both SVG-55 and SVG-68 together, including all their component readings. Fit the free joint model for U1, U2, U3 and U4_7 using accelerated numerics and the default undifferentiated-bed setting. Compare the same split with all section flags reset to `unknown`. No tuning used the withheld totals.

| Site | Measured total (cm) | All flags unknown (cm) | Audited sections (cm) |
|---|---:|---:|---:|
| SVG-55 | 11.50 | 7.36 | 9.94 |
| SVG-68 | 15.00 | 13.80 | 13.41 |

The error decreases at 55 and increases at 68. This two-site diagnostic tests the effect of regrouping. It cannot establish a general improvement in prediction.
