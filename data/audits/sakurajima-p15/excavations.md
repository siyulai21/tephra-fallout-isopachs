# Sakurajima P15 · Excavation evidence

[Changed records](../../sources/sakurajima-p15/excavations.csv) · [Survey](../../inputs/sakurajima-p15-reported.csv) · [Phase register](../../inputs/sakurajima-p15-phases.csv) · [Source hashes and counts](excavations-provenance.json) · [Original station audit](README.md)

The survey now has **35 sections** and **35 phase rows**. The [Sōo wall audit](../soo-deep-walls.md) adds 19 conditional ceilings from four excavations. See the [sensitivity and holdout checks](../soo-deep-checks.md).

### Earlier inventory at 0858c0e55

The earlier survey contained **16 sections** and the register had **16 rows**. The field reports support 3 new conditional upper limits. The limits concern the full local P15 fall, including fines. No individual eruptive phases can be resolved here.

## What the limits mean

The [GSJ 737 workbook](../../sources/sakurajima-satsuma/gsj-737.xlsx) supplies site positions in D/E and the linked [station marks](stations.csv) identify occurrences. Its scatter codes have no numeric meaning. Reuse the native location once per site. Preserve the original map decisions as a historical record. The [Japanese excavation archive](https://www.jomon-no-mori.jp/) supplies the vertical evidence. Search terms included the site names, P15, Sz-15, 層序, 軽石, 混 and 平均厚. Use the printed P numbers and stratigraphic order even where older age estimates differ.

Take H in cm as the full span of all adjoining soils assigned to the event in one succession. For 平均厚 the target is the **mean over the same preserved footprint**. Adding adjacent means requires common spatial support. No individual trench maximum follows. Use the tabulated widths at their printed precision. Unless a section drawing or trench is specified, these limits apply to the standard columns only. The coordinates represent excavation areas. Applying a limit there assumes the model varies little across the preserved area.

A buried sequence with both neighbours and dispersed pumice through a nonvolcanic or mixed soil supports a conditional local bound. The enclosing matrix allows space for dilution and some compaction. Let q be the retained fraction of the original local bulk volume after packing changes and f the fraction of the host occupied by that material. For the same area, qT = fH. The adopted T ≤ H requires q ≥ f and all event material remaining locally to be inside the selected units. The reports document the surrounding succession and admixture but give no independent q or f. Treat the inequality as conditional on retention and packing. The soil thickness provides no independent test of those assumptions. `complete` describes the interpreted coverage of the host. Correlation uncertainty is separate.

For sensitivity, halving q relative to f doubles each ceiling. If erosion, export of fines, unrecognised tails, strong compaction, unmatched averaging areas or a different source breaks the transfer, omit the affected record. Treat records using the same table as dependent in any joint comparison. No positive minimum follows from a clast, a concentration width or a sample count alone.

### P15-17 · 1A-01 前原和田遺跡 · ≤ 45 cm

Tentative P15 in hard red-pumice-bearing soil XIV at 7T. Scaled between XIII and XV with outward rounding. GSJ 737 X2, site proxy. 130.884444° E, 31.72° N.

[Report 181, 前原和田, pp. 11–14 (PDF 22–25), Figs. 4–5 and 7](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0181.pdf#page=22) identifies scattered red pumice provisionally as P15 and describes generally good preservation with local disturbance. Use the traced section 7T, clear of root channels. Fig. 5 gives identity and order only. The soft soil XV separates XIV from another red-pumice level.

On the unrotated PDF 25 render at 2.25 px/pt (1340 × 1895, top-left origin), depth increases toward the right. The 3 m bar at x ≈ 1125 runs from y ≈ 1346 to 1586. That gives 80 px/m, checked against the 397 and 396 m ticks about 79–80 px apart. At y = 1350 beside the XIV label the contacts fall at x ≈ 296 and 323. This yields 33.75 cm of soil. Nearby readings at y = 1330 (295–326) and 1355 (296–324) test placement on the wavy boundaries. Allow one pixel per contact and use the lower scale, giving (31 + 2) × 100 / 79 ≈ 41.8 cm. Round up to 45 cm. Use one upper limit from this transect, with no addition from the other readings or trench 8.

### P15-21 · 1A-16 宮ヶ原遺跡 · ≤ 40 cm

Tentative P15 in hard soils XIVa (10 cm, abundant) and XIVb (30 cm, few at top) between clay XIII and XV (P17?). GSJ 737 X17, site proxy. 130.942222° E, 31.554722° N.

[Report 173, Miyagahara, p. 20 (PDF 35), §2 and Table 2](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0173.pdf#page=35) gives the standard succession from surviving strata. Road works near Route 495 removed overburden locally as deep as X or XI. Use the buried succession with both enclosing units preserved, excluding profiles cut down to the target or deeper. The authors do not report how many faces enter each mean. Their surviving sequence resolves a separate 4 cm P11 pumice horizon in VII and a 40 cm P14 ash in IX. XIV and XV carry explicit question marks. These refer to distinct older levels beneath the Satsuma ash.

### P15-22 · 1A-21 野方前段遺跡B地点 · ≤ 36 cm

Orange P15 pumice in XIII (16 cm, sparse) and XIV (20 cm, dense), bracketed by XII and XV (P17). GSJ 737 X22, site proxy. 130.928055° E, 31.503611° N.

[Report 173, 野方前段 B, p. 168 (PDF 187), §2 and Table 2](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0173.pdf#page=187) pairs the mean widths with pumice abundance in each soil. Restrict to B. The A excavation and the neighbouring Tenjindan site are separate. This column extends to XVII above Shirasu. The distinct 12 cm P7 pumice bed in IVb and 12 cm primary Akahoya pumice in Vc illustrate the preservation of fall beds apart from the mixed soils in this log. Cultivation and pumice removal in II concern the much younger An’ei deposit.

## Other checks

[Kiriki, pp. 395 and 398](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0091-3.pdf#page=397) gives 11 cm for XIV between the dark XV soils and XIII (different source, Mōeshima). Sample 4 supports the existing P15-19. The broader full-host correction at the same trench affects P17 alone. Do not import the P15 label from nearby profiles to Tenjindan XII–XIII, which [report 6, p. 10](https://www.jomon-no-mori.jp/old/pdf_data/H46001-3-0006.pdf#page=27) explicitly assigns to P16.

The [receipt](excavations-provenance.json) links the earlier revision and records SHA-256 for the field reports and revised files. It supersedes the earlier counts and decisions for the IDs listed here. All other rows retain their earlier readings.
