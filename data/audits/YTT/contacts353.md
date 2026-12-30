# Expedition 353 ash contacts in the Bay of Bengal and Andaman Sea

**30 December 2026 UTC.** Two independently logged widths now bound each of
T023 and N006 in the [regional survey](../../inputs/ytt-sonne-reported.csv)
and [fit](../../inputs/ytt-sonne-fitting.csv). The [section register](../../inputs/ytt-phases.csv)
also restores two companion recoveries, K04 and T024, for use as partial
sections. Its 120 sections include 74 assessed as complete and 46 partial.
The survey keeps 111 observations, one per regional reading, including just
one at each of U1445–U1448. Neighbouring holes sample the same fallout
within tens of metres. Adding their thicknesses or giving each independent
regional weight would overrepresent these stations.

This updates the [Chala edition](chala.md) at commit
`f4138b79b8a80c5b101da072d3eecc1c15eef2c3`. Match the IDs below to
the [site ledger](second-review/sites.csv) and [earlier hole decisions](drill-holes.md).
The [new hole register](companion-353.csv) supplements [prior locations](core-positions.csv).
The changes concern the preserved bed. None establishes the amount lost,
reworked or supplied by a particular pulse.

## Evidence and scale

[Kutterolf et al. (2023)](https://doi.org/10.1016/j.jvolgeores.2023.107879)
identify event C1 with the Youngest Toba Tuff. This review checked their
[workbook](https://ars.els-cdn.com/content/image/1-s2.0-S0377027323001361-mmc3.xlsx)
directly. G and D below give Excel **row numbers** in appendix tables G
(hole, contacts and correlation) and D (glass averages and event ID).
The 73.7 ka ages in D follow the correlation. They supply no independent
dates. The descriptions in Table 1 and §§3.1, 5.1.1 and the possible
co-ignimbrite source in §5.3.1 follow the previous article audit.
The OceanRep article mirror returned HTTP 503 and direct publisher
article access returned HTTP 403 on this pass.
The four revised rows retain undifferentiated distal fallout with ambiguous
source phase. Multiple glass groups in one bed do not resolve separate
fallout pulses.

Read the expedition's visual core descriptions at their native PDF scale.
The graphic lithology column occupies x = 136.62–183.78 points on a
612 × 792 point page. Recover the ash-pattern clipping rectangles
(e.g. PyMuPDF `page.get_drawings(extended=True)`, clip scissor bounds).
Take y positive down from the page top. The core starts at about 199.32 pt.
Successive metre ticks at x = 54.2–58.3 pt are 49.50 or 49.56 pt
apart. Both calibrations give the same rounded widths. Divide the vertical
span by 0.495 pt/cm and round the result to the nearest half centimetre.
The original section picks below are in cm, depths below seafloor in m.
The photographs check continuity and identification. They do not give a
second independent replicate of the shipboard log.

| ID and hole | Section and specialist contacts | Graphic log page and y limits (pt) | Graphic width | Retained width (cm) |
|---|---|---|---:|---:|
| T023 U1446A | 3H-1, 115–121 · G33, D161, 163–164 | [3](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1446.PDF#page=3) · 255.54–259.20 | 7.39 | 6–7.5 |
| K04 U1446C | 2H-6, 10–15 · G37, D169 | [26](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1446.PDF#page=26) · 558.78–561.48 | 5.45 | 5–5.5 |
| T024 U1447A | 3H-3, 18–24 · G40, D173, 175–176 | [3](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1447.PDF#page=3) · 356.76–359.76 | 6.06 | 6 |
| N006 U1448B | 1H-4 to 1H-5, 136 through 6 · G48, D195, 197–198 | [61](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1448.PDF#page=61) · 488.94–500.58 | 23.52 | 20–23.5 |

Use the spread of same-hole contact interpretations, conditional on
retention of primary ash. The graphic interval can take in a gradational
or mixed margin that the specialist picked more narrowly. Drafting and
rounding alone could account for a half-centimetre difference. The bounds
describe gross ash-bed readings, without a confidence level, purity
correction, decompaction or rescaling by piston-core recovery.

## Decisions by hole

**U1446.** [Fig. F7A](https://publications.iodp.org/proceedings/353/106/figures/06_F07.png)
shows the pale band around 114–121 in A. The upper transition is diffuse.
The subhorizontal base, normal grading, ash slide at 119 (14.99 m) and
host sediment on either side support a complete local reading. The
[chapter](https://doi.org/10.14379/iodp.proc.353.106.2016) gives 5.5–9 cm
across holes. The largest interval belongs elsewhere. In B, K02, G35
and D166 identify 2H-5, 121–127. [Page 23](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1446.PDF#page=23)
has an ash pick of about 9 cm (555.78–560.28 pt) and slide at 122.
The specialist describes a pod. Its vertical extent cannot constrain
a continuous local sheet.

In C the graphic bed and the thin light band coincide. Disturbance
symbols lie farther down the core. The irregular, disturbed base in the
specialist description still limits primary preservation, so keep only
a partial section. The slide at 13 is at 15.19 m, inconsistent with
the 15.02 m depth in G37. Use section and sample identifiers. Table T14
places the tops of A-3H and C-2H at 13.800 → 14.617 and 7.900 → 8.475 m
on the composite scale. The slide depths become 15.807 and 15.765 m,
4.2 cm apart. This supports the tie independently of nominal depth.
Both 9.5 m drives over-recovered (9.77 and 9.76 m).

**U1447.** The [Unit I account](https://doi.org/10.14379/iodp.proc.353.107.2016)
tentatively identifies YTT in B only, yet describes a separate recovery
in A at 21–27. [Fig. F9A](https://publications.iodp.org/proceedings/353/107/figures/07_F09.png)
and the visual log show a continuous, normally graded band with irregular
base and diffuse top. The later glass assignment identifies the A bed.
Its picks are displaced by 3 cm from the shipboard interval, preserving
the same 6 cm width. The ash slide at 26 is at 16.03 m against 15.92 m
in G40. Disintegration and 9.93 m recovery on a 9.5 m drive leave T024
partial even though the preserved bed has a measured width. Exclude the
3H-2 slide at 89 with foraminifers and iron sulfides, and the much deeper
Oldest Toba Tuff (12H-5, G41, D177).

Keep K03 as the single regional reading at U1447. B-3H-1, 130.5–136
matches the 5.5 cm band on [page 89](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1447.PDF#page=89)
(263.94–266.64 pt, nearby slide at 137). The B assignment remains
tentative. Table T18 gives no tie for B-3H. Do not transfer the A offset
or chemistry to the B section.

**U1448.** In B the ash crosses a section cut. The specialist width
is (150 − 136) + 6 = 20 cm. D196 has 142 in the standard-deviation
label, but the three averages and G48 agree on 136 and 20 cm.
The shipboard graphic spans about 5.85–6.09 m with host on both sides
and no missing interval across the join. Keep the irregular-based bed
as locally complete. The deeper ash slide at 97 in section 5 (6.97 m)
falls in C2 (D199, 93–98), a different event.

[Subunit Ia](https://doi.org/10.14379/iodp.proc.353.108.2016)
assigns 5.85–6.09 m to A and 5.53–6.09 to B. The **56 cm** implied for B
appears to combine an A top with a B base. In A, [page 2](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1448.PDF#page=2)
gives 354.30–371.10 pt above a core start depth of 2.40 m, or about
5.53–5.87 m. The A slide at 26 in 2H-3 is at 5.66 m.
[Fig. F9A](https://publications.iodp.org/proceedings/353/108/figures/08_F09.png)
and the specialist description indicate flow-in. Hold T025 (G44, 29 cm
against 15–46 contacts). The logs explain the discrepancy without
presuming a wholesale reversal of the hole labels. In C, K05, the
[terminal 12 cm band](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1448.PDF#page=118)
(482.04–487.98 pt) still leaves the base unrecovered. Retain the >11 cm
constraint from G51 only in the section register.

**U1445.** [Fig. F8](https://publications.iodp.org/proceedings/353/105/figures/05_F08.png)
supports the contrast between the inclined, disintegrated T022 in A
(G28) and horizontal N005 in B (G30, 2H-6, 42–50).
[Page 79](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1445.PDF#page=79)
locates the B slide at 45, 12.45 m. The 13.83–13.93 m description
in the [chapter](https://doi.org/10.14379/iodp.proc.353.105.2016)
matches the A slide at 99, 13.89 m. Keep B's 8 cm once.

The shipboard photomicrographs independently locate ash at U1445B
2H-6, 45 (Fig. F9A–B), U1446A 3H-1, 119 (Fig. F9F) and U1448A
2H-3, 26 (Fig. F8C). The last confirms ash in A above 5.85 m.
They verify the section labels and presence of glass only.

## Location and search checks

Apply degrees + minutes/60 to Table T1 for each hole. K04 is at
19.08369167° N, 85.73463333° E, about 24 m north of U1446B, which is
about 19 m west of A. T024 is at 10.79010167° N, 92.99999833° E.
U1447B lies about 21 m south and 5 m east. The operations accounts give
nominal 20 m offsets. Published precision does not establish survey
accuracy. The inherited caldera reference is unchanged.

Crossref searches for “Youngest Toba Tuff U1447A U1446A tephra” and
“U1448B sediment Toba ash 10 cm” yielded no stronger contact pairs.
Crossref and OpenAlex returned HTTP 429 for “安达曼海 岩芯 多巴火山灰”
and “Samudra Hindia lapisan abu Toba termuda”. Revisit the holds if
section-scale LIMS records resolve disturbed margins or another intact
recovery becomes available. No hold or search failure implies a zero.

## Source checksums

Checked 30 December 2026 UTC. External files remain with their publishers.
The digests cover whole files, including complete visual logs before page
extraction. Only the readings and interpretation are recorded here.

| Original source | SHA-256 |
|---|---|
| [Kutterolf et al. appendix workbook](https://ars.els-cdn.com/content/image/1-s2.0-S0377027323001361-mmc3.xlsx) | `15e194bbaf2ac19def29bf02ab45e69a4c0ad07affcd4ec3c40f5aff8b2f5a83` |
| [U1445 report](https://publications.iodp.org/proceedings/353/105/353_105.html) | `24a9a0646483c6119f545228568d5c6899f3493e4ca54773edecb463e15adfe5` |
| [U1445 T1](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_105/353_105_T01.CSV) | `5446db8b393a0d1efef8d317949a9035e478e7d9b8d6f360c39fd42286557aac` |
| [U1445 Fig. F8](https://publications.iodp.org/proceedings/353/105/figures/05_F08.png) | `a7503a6c7349320f37a4d4423b682a32f4aab3a06f5baa078be699ededdf7617` |
| [U1445 Fig. F9](https://publications.iodp.org/proceedings/353/105/figures/05_F09.png) | `0812f2dac1338df93bbae11ee6869e8869075fef7a37fc0747ea34d4aab9190d` |
| [U1445 visual log](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1445.PDF) | `66a797371b3d010740044ad0ef87357c6057bd3cb2d4f6da59ae6fdf3a805c69` |
| [U1446 report](https://publications.iodp.org/proceedings/353/106/353_106.html) | `542e4a94de7f27f2ae5c86af1f58256700ea0ba5477296c6bd46af71b361cbb0` |
| [U1446 T1](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_106/353_106_T01.CSV) | `62a235f135cfa6410f4fa71304fd800282e1727a525feaf9aa0e495b79a5c223` |
| [U1446 Fig. F7](https://publications.iodp.org/proceedings/353/106/figures/06_F07.png) | `b2934f859634f9ffb2862c434bbd6b780f90b4a2a84217631086b574a8ef971a` |
| [U1446 Fig. F9](https://publications.iodp.org/proceedings/353/106/figures/06_F09.png) | `6f8ee19feb8996c6321617e0a58a7fe60402af6b5a1b77d448fc79489fc51577` |
| [U1446 visual log](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1446.PDF) | `f5c74d9e89064779f82063c664ab14e4a95ac8290e620f633ea1f04f9e749363` |
| [U1447 report](https://publications.iodp.org/proceedings/353/107/353_107.html) | `66841bb87ecc5597033b6f20a427b027d425701d4ba7b2d314fbd60e7c2f832e` |
| [U1447 T1](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_107/353_107_T01.CSV) | `f80f7bfa0f339e37ef4de2184316420781a443d6d78b6c9a7265cdd67f51c37b` |
| [U1447 Fig. F9](https://publications.iodp.org/proceedings/353/107/figures/07_F09.png) | `0580a5402721b5a28992bb4f67a0695e9bf5a5a5725547bf3f512499169b3c69` |
| [U1447 visual log](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1447.PDF) | `56879dcdadb631df2299d7d6d9081fb178cb18425cd6271331620c1ece1a677f` |
| [U1448 report](https://publications.iodp.org/proceedings/353/108/353_108.html) | `916c21cada50b3b60d003aad3feecb07ffd925c958dc6dd536e727e02906127a` |
| [U1448 T1](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_108/353_108_T01.CSV) | `94129d1dfd7a82b3a3482d76c3b73d0b9310231dab1d1c9c8436ffed3c41278b` |
| [U1448 Fig. F9](https://publications.iodp.org/proceedings/353/108/figures/08_F09.png) | `7a089a4dd77a2e8ce29c83894fe704707693a8168ac5bb58fff5c44f82d9d68f` |
| [U1448 Fig. F8](https://publications.iodp.org/proceedings/353/108/figures/08_F08.png) | `ba881b41734e15ac5fca42edf7a6600b94da1c281adf895fbccf7cea26c405ca` |
| [U1448 visual log](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1448.PDF) | `fd6f6907a0ee2c68bc9c79b9967709eebf1e28e94ba2e9cfb611d8c0cf58777b` |
| [U1446 T14](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_106/353_106_T14.CSV) | `5477801d2d4e67a5ac7a79dae5131312a3ae031bc3291666686733dacf89b451` |
| [U1447 T18](https://publications.iodp.org/proceedings/353/EXP_REPT/TABLES/353_107/353_107_T18.CSV) | `b80d8ba1b0d22981933ca03e017bdac1bc96abc09aed90e3d0be59b516d59ee9` |

## Contact sensitivity

The primary section SPS volume changes from 1,496.08 to 1,492.41 km³. With all other readings and settings fixed, dropping both companion holes gives 1,499.05 km³. Taking the two thinner contact choices as points gives 1,489.58 and taking both thicker ones gives 1,495.45. Omitting N006 gives 1,488.42. These alternatives test contact placement and retention separately.

On the same revised spatial blocks, mean absolute log error at 64 common measured sections rises from 1.757 to 1.766. The original eight intervals also worsen slightly (1.764 to 1.773). Adding the two new ranges lowers the reported interval average to 1.480 through the change in membership. K04 and T024 enter whole-section validation as minima. Their held-out log violations are 0.437 and zero respectively.
