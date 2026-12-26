# Shikotsu · separating fall beds from flow deposits

**Current primary survey** · [293 sites and holdout scores](../../../eruptions/shikotsu-1/README.md) · [Three-scale map](../../../eruptions/shikotsu-1/results/angular-reach+regional-flanks/deposit.png)

The section survey now supplies the catalogue fit. Earlier comparisons below retain their original targets and methods.

**[Primary map](../../../eruptions/shikotsu-1/results/angular-reach+regional-flanks/deposit.png)** · Angular Reach with regional flanks · 293 sites · **154.692 km³** of bulk fallout

The [Pacific core review](README.md#pacific-core-corrections), 360 cm Opoppu minimum and six basal packages fitted at their minima are unchanged. The map gives 244 cm against the Fumonke minimum of 140 cm. Adding this near-source exposure moves Y00-080 into the outer holdout. The measured loss there changes from 1.631 to 1.622. The 95% intervals now cover 62 of 63 measured beds in that band, up from 60 of 62.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.277 (228) | 96.2% | 1.501 (49) | 0.442 (6) | 1.961 (10) |
| Quadrants | 1.717 (228) | 98.8% | 1.092 (49) | 0.293 (6) | 2.135 (10) |
| Outer distance band | 1.622 (63) | 98.4% | 3.780 (3) | 0.834 (3) | 3.007 (5) |

[Previous regional-flanks fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0d2f0c4bbe7496bca4f0e589a4bd1d0084c9e382/eruptions/shikotsu-1/results/angular-reach+regional-flanks/README.md) · 154.708 km³. Compare losses within each observation type. The samples can change when the outer distance band is redrawn.

[Principal survey](README.md) · [Phase register](../../inputs/shikotsu-1-phases.csv) · [Expanded survey](../../inputs/shikotsu-1-expanded-reported.csv) · [Fitting data](../../inputs/shikotsu-1-expanded-fitting.csv)

## 覚生川 · what can be added at Opoppu

[Nakagawa et al. (2018), pp. 250–263, Figs. 2–9 and 15](https://doi.org/10.5026/jgeography.127.247) distinguish phreatomagmatic A, Plinian B, the main flow sequence C, later D–E flows and terminal F. Section IV describes Loc. 3 as the type exposure supplemented by nearby faces. The [earlier review](distal-review.md) uses one approximate S009 locator for the reach. Use that same proxy for the logs below. Do not infer three independently positioned sites or join the logs by coordinates.

| Log | Measured primary fall in cm | Scope |
|---|---|---|
| OPP-A | A2a upper ~20 and A2b upper ~10 | Figs. 5 and 7, pp. 252–255. A1 and the lower members of each couplet are surges. The adjacent photograph covers a different window from Fig. 8. Register only. |
| OPP-B1 | B1a ~10, B1b ~220, B1c 70, B2d 60 | Figs. 5, 8 and 9, pp. 254–257. One continuous B column. The reported ~3 m of B1 checks the three parts. Add the separate top pumice of B2 once. Use **≥360 cm** in the revised survey. |
| OPP-F | F1 ~30 | Figs. 3 and 15, pp. 261–263. Fall above reworked material. F2 is surge. Final activity is exposed at Loc. 2. No demonstrated common vertical with the B measurement. Register only. |

B2a and B2b alternate surge and fall without separate numerical fall depths. B2c is a flow, as is B3. The text reports some charcoal in B2d but explicitly identifies it as pumice fall. Preserve the mixed intervals outside the subtotal. The B–C boundary shows erosion. No inference of absent fallout from the time breaks beneath the later units. The reviewed Japanese paper has SHA-256 `7e84b878f3d7f70b2ad7955dc20e1fb69641998db94945b077a96ba0b3c03e84`.

## Fumonke River, Tomioka (IRG-2020)

[Iwamizawa Research Group (2020), pp. 105–106, Figs. 1–2](https://doi.org/10.15080/agcjchikyukagaku.74.3_105) locate the Abira field section at 42°46′38″ N, 141°46′54″ E on a digital GSI map. Treat these as modern geographic coordinates at the printed precision. The nearest register site, GUIDE-3, lies 307 m southeast and exposes A1–A2–B1. IRG-2020 instead records the upper white Spfa1 pumice directly beneath the white to pink Spfl flow deposit. A11 and S095 lie 1.42 and 2.34 km away. Keep the sections separate.

The Fig. 2 column ends within Spfa1 at a wavy cut. Record **at least 140 cm** of the named fall package in a partial section. The paper gives no finer pulse assignment. Exclude Spfl, the overlying secondary sandy gravel, Yo.Ps-3 and En-a. The dated plant material belongs to a peat-rich lens within that gravel.

To repeat the reading, render the [source PDF](https://www.jstage.jst.go.jp/article/agcjchikyukagaku/74/3/74_105/_pdf) (SHA-256 `6074c6f8ed8a2c6af3982fced75aa2245c5de7a72441d084c3bde52b55f164ab`).

```sh
pdftoppm -f 2 -l 2 -singlefile -scale-to 5000 -x 520 -y 1460 -W 710 -H 1590 -png article.pdf column
```

Read y down from the crop top. The 3 m bar spans y = 132–468. The Spfa1 top lies at y = 1304–1308, the cut at y = 1479–1492. Allow five pixels inward at each end and five extra on the bar. This leaves 300 × (1474 − 1313) / (468 − 132 + 5) = 141.6 cm, rounded down to 140 cm. As a check, the gravel spans about 610 px or 5.45 m, consistent with the reported ~5.5 m.

[Nojo et al. (2008), p. 309 and Fig. 3](https://doi.org/10.15080/agcjchikyukagaku.62.5_307) describe Spfa1 scattered or concentrated in silt at Naganuma. The host sediment thickness cannot be read as a separate primary pumice bed.

## Other logs and offshore checks

* S060 Bibi (WS-7-1), A11 and A13 (GSJ LVI 2 photographs), KHD-1, NGA-2 and L1 (Oka sections) isolate fall below current deposits. Preserve 600, 400, 50, 110, 30 and 30 cm as bed depths, respectively. They now supply minima for the broader target. A12, HAM-3 and Misawa already had open lower bounds. Use the 450 cm B1 trench minimum once at the published Misawa proxy. The earlier pit 123 m away supplies no increment.
* The [398 candidates](localities.csv) and [second review](second-review.md) distinguish mixed columns, offshore envelopes and Yamagata point symbols. The Spfa-1 name alone cannot distinguish a particular pulse, resolve co-ignimbrite material or demonstrate recovery of the whole fall. Keep both guide-stop ceilings conditional on the exposed packages. No extension of them to unseen beds.
* In [Aoike et al. (2010)](https://www.palaeo-soc-japan.jp/publications/87%20Aoike%20et%20al.pdf), T11 at C9001A, C9002B and C9001C spans 28.40–28.56, 29.47–29.62 and 30.30–30.39 m. These give the earlier S199–201 readings of 16, 15 and 9 cm. The 7 cm NP02 bed and 7 cm 1150A host ceiling remain different kinds of evidence.
* **S201 in both surveys.** [Matsu’ura & Komatsubara (2018), §4.1 pp. 8–9, Fig. 3 and Table 2](https://doi.org/10.5918/jamstecr.26.1) re-examined C9001C. G2 at 30.24–30.48 m comprises 7 cm of clay with pumice, 4 cm of pumice, then 13 cm of clay with dense pumice. Upper contacts are unclear. Use **4–24 cm** as a conditional retained-ash range. The lower endpoint requires primary origin of the central pumice and the upper assumes no export from the host. The earlier 9 cm observation lies inside this range. Do not use the 30.21–30.51 m glass sampling span or add the reworked G1.3 and G1.4 spikes. Preserve S199 and S200 as measured in other holes.
* Rechecked [Nakamura et al. (2013), Table 1 and §5.5](https://doi.org/10.3720/japt.78.79). Keep 3296 #14-044 (0.1 cm), 3299 #14-135 (0.5 cm) and 3304 #08-139.1 (0.1 cm). The two shallower 3301 patches have redeposition flags and the deepest (#10-076) is a 0.1 cm patch without a representative thickness or a stated local maximum. See [station checks](../../sources/shikotsu-1/README.md) and [the different Aso-4 horizons](../Aso-4/occurrence-review/PHASES.md).

## Limits of the A2 and Sea of Japan assignments

At [field-guide Stop 3](https://doi.org/10.5575/geosoc.2018.0038) in Hayakita–Tomioka, Nakagawa et al. (2018), p. 484 and Fig. 13, describe ~10 cm of alternating white pumice and pink ash between the 1–3 cm A1 surge and B1. Use the printed stop coordinates in [GUIDE-3](localities.csv). A11 is a different face 1.18 km away. The complete mixed A2 package can cap its retained **airborne portion** if erosion or compaction did not reduce that interval. Assign one approximate 10 cm upper limit to A2a and A2b together. Their individual contributions here are unmeasured. The 3 m composite includes surge deposits and erosion higher in B2/B3. The section remains partial and the A2 ceiling never limits total fallout. The phase register gains one row while the survey stays at 292 sites.

The three accepted MD179 horizons retain their measured depths and complete local coverage. [Nakamura et al. (2013)](https://doi.org/10.3720/japt.78.79), Table 1, Fig. 2 and §5.5, pp. 84–85, discuss the fine bubble-wall glass and suggest dispersal of co-ignimbrite ash by secondary explosions. [Nagahashi et al. (2018)](https://doi.org/10.4116/jaqua.57.65), pp. 66 and 71, contrast those horizons with other distal occurrences and leave three possibilities for widespread Spfa-1. Preserve **pumice fall, co-ignimbrite ash or both** as ambiguous alternatives in each of 3296, 3299 and 3304. These are process-level candidates, with no tie to a specific proximal B subunit. Each is one observation. The earlier undifferentiated label could admit an assumed full-sequence total. Do not extend these alternatives to the unlogged stations. No change to the exclusions at 3301.

## Bibi, Shirataki and the Shizukawa borehole

**S074 · Bibi borrow pit, Tomakomai.** [Yanagida (1994), pp. 205–206, Figs. 1–2](https://doi.org/10.4116/jaqua.33.205) identifies Katsui’s fossil forest locality D. The printed 42°44′26″ N, 141°43′28″ E converts to the exact coordinate pair recorded for GSJ feature 74. The paper predates JGD2000, so the numeric match identifies the record without implying metre-scale spatial accuracy. Keep S060, the 6 m Bibi log about 2 km north, separate.

Here `Spfa1_package` refers to the bedded **pumice fall beneath Spfl**. The column and text identify at least 3 m of 0.5–5 cm pumice with bands at 0.5–1 m spacing and standing trunks. The 5 m overlying pyroclastic flow and 3–4 m of younger cover are separate. These contacts and the described facies establish `certain` attribution to this pumice package. The base was unseen. Keep `phase_subset`, a 300 cm minimum and a partial section. Neither the bands nor the 10 cm diameter of the dated trunk provides a separate thickness. Individual eruptive pulses remain unresolved. The source PDF has SHA-256 `5d5d633b8e9b3d92becefd20472928e78b68f44103ba1a7dff24b1661a59f484`.

**S034 · Shirataki check.** [Nakamura, Hirakawa and Naganuma (1999), Figs. 1–2, pp. 618, 620, 627](https://doi.org/10.5026/jgeography.108.5_616) show Loc. 5 behind the starch factory on the north side of the valley, near the [GSJ coordinate](https://maps.gsi.go.jp/#13/43.880278/143.165000/). The logged Sit2b ash is about 10 cm thick, about 5 cm below Sit1 and above fan gravel. The authors correlate it with Spfa-1 using glass (about 95%, refractive index near 1.502) and orthopyroxene (γ = 1.730–1.735). This supports the existing 10 cm local bed. It cannot establish a separate observation or a particular airfall pulse. The nearby Sit2a sections represent Kc-Sr. Preserve the undifferentiated assignment. PDF SHA-256 `b15e96ac587c476f02c5e59e373875139fe1db601ce3617a910a9f244f55a2c9`.

**Shizukawa.** [Kondo et al. (1984), p. 317 and Fig. 3](https://doi.org/10.4116/jaqua.22.313) report 12.2 m for SZ-VIIb. This interval contains Spfa-10, -8, -7, -4, -3, -2 and -1 plus loam. The logged aggregate provides no useful separate thickness for Spfa-1. Exclude it.

## Spfa-1 in the original field surveys

For 64 stations, the source explicitly identifies the fall package. `Spfa1_package` with `phase_subset` and `certain` records that level of attribution. Individual B pulses remain unresolved. All amounts, qualifiers and station coordinates stay as published in the [survey](../../inputs/shikotsu-1-expanded-reported.csv).

* **59 Y00 stations.** [Yamagata (2000), pp. 447–448, Figs. 3–4](https://juen.repo.nii.ac.jp/record/4757/files/kiyo19_2-04.pdf#page=3) defines Spfa-1 as Unit 4 of eleven, separates Spfl (5–7), and maps the thickness of Unit 4 in the section on pumice fall. Use only the [accepted individual Fig. 4 symbols](map-registration.csv). Fig. 3 shows a current interbed in the idealized column. It supplies no additional fall thickness. The 600 cm Bibi maximum is already represented at S060. Around Noboribetsu (Y00-011, -012, -013) the author considers a possible south-directed fall unit within this distribution. Preserve its reported Spfa-1 membership without assigning the same pulse to both lobes.
* **Local coverage.** Yamagata restricts other minor units to the caldera surroundings and describes poor exposure under thick current deposits there. At the two rim-area symbols Y00-005 and Y00-009 (about 10 and 14 km from the vent) only the selected Unit 4 bed is established. Mark both sections `partial`. The other 57 accepted symbols are farther afield, where the author's local inventory supports retaining `complete` as an inference. The map alone supplies no observed upper or lower contacts. No missing phase receives a zero.
* **Yamamoto's sampled columns.** [GSJ Open-File 632 (2016), §§3.1–3.2, pp. 28–29 and §3.4.2, p. 37](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf#page=28) defines the sampled deposit as Plinian fall preceding the main flow. The two tables printed as 3.2 pair thickness with grain-size measurements. Kōwa 150513-2 (three samples, mean −0.96 φ) lacks the base. Keep ≥300 cm and partial coverage, excluding the nearby maximum borrowed for a simulation. Shoya 150514-1 (two, 1.76 φ) and Nishihakutsu 150605-2 (two, 0.32 φ) have whole-bed readings of 60 and 130 cm. The author reports no marked vertical grain-size change. Retain the [Misawa trench and Tomikawa-higashi duplicate decisions](README.md).
* **GUIDE-4 and GUIDE-5.** [Nakagawa et al. (2018), p. 485, Figs. 14–15](https://doi.org/10.5575/geosoc.2018.0038) identify Spfa-1 above Kt-1 in both pits, describing the poorly sorted stratified upper part at Stop 4 and the fall sequence at Stop 5. The exposed package bounds fall conditionally. Keep the [320 and 250 cm ceilings](localities.csv) and partial sections. Neither the internal facies nor the original top is separately measured.

### Three contrasting distal logs

[Nagahashi et al. (2018), §II p. 66, Fig. 2, Table 1 and p. 71](https://doi.org/10.4116/jaqua.57.65) explicitly allow distal pumice fall, ash from the pyroclastic flows, or both. They contrast the glass populations of these three occurrences and suggest different source units could dominate. Use the same three `ambiguous` alternatives as at MD179. Preserve each observed local bed once, with complete local coverage and no division of its thickness.

| Section | Evidence |
|---|---|
| S195 · Lake Inawashiro INW-A2144 | 0.2 cm, very fine material dominated by flat glass shards |
| S196 · Miwa, Koshimizu | 10 cm of weakly laminated pale pink ash on slightly pedogenized loam, predominantly intermediate with flat shards. Exclude the overlying 3 cm probable Mashu ash and reworked material. |
| S197 · SO219A-GeoB16442-1 A296 | 3 cm, medium to fine sand, predominantly intermediate and vesicular shards with a small flat component |

Yamagata's discussion of possible co-ignimbrite ash in Shari and Konsen concerns occurrences beyond Fig. 4. [Takarada et al. (2022), GSJ LVI 02, §3.6, p. 11](https://www.gsj.jp/data/LVI/02/GSJ_MAP_LVI_02_2022_D-L.zip) explicitly combine early pumice and ash separated from eruption columns and currents. No general membership follows from the GSJ layer name. Preserve the unresolved assignments outside the evidence above.

PDF SHA-256 values for replay

| Source | SHA-256 |
|---|---|
| Yamagata | `c888dcad260aa5e258764e9fa9e5ea190caa54473f39f7966315533399acc809` |
| Yamamoto | `1e62364bb25f06a00dbef209ed9343f91f4f0c7d5f9fc477e68ce0e376c85ef2` |
| Nakagawa | `0262966f9860330d4ade6ed8870adec38b2ab2df9a0a16b817103a6209704acc` |
| Nagahashi | `bdd692852ff02189f890d607a61136a5ed26238f0e7e2ad9cd5885b93846be1f` |

## Survey comparison

The [previous edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/cfcf6baa4b74a39d345e73b54e1fb96a7bf78b12/data/audits/shikotsu-1/PHASES.md#survey-comparison) preserves the earlier transport-trend comparison, the 9 cm T11 control and the first regional-flanks results. Here all rows use regional flanks. Scores are mean negative log losses for measured beds. Counts differ after the reassessment.

| Survey | Bulk km³ | Geographic | Quadrants | Distal | Distal 95% coverage |
|---|---:|---:|---:|---:|---:|
| Expanded before Pacific review | 181.94 | 1.3224 | 1.7396 | 1.7671 | 61/65 |
| Current principal | 154.53 | 1.2882 | 1.7106 | 1.6244 | 61/63 |
| Current expanded | 154.71 | 1.2925 | 1.7140 | 1.6310 | 60/62 |

In the expanded survey the new readings at S189, S191 and S192 move three measured beds to range, minimum and ceiling respectively. S190 moves to the cruise longitude. S201 already used the reinspection. The lower measured losses therefore compare different samples. Distal range loss rises from 2.140 for four intervals to 2.981 for five.

The expanded median gives 459 cm at Opoppu against the 360 cm minimum and 12.0 cm within the 4–24 cm envelope at C9001C. At S189, S190 and S191 it gives 9.83, 6.00 and 4.59 cm, below all three lower endpoints. These are in-sample checks. The [offshore sensitivity tests](README.md#how-much-the-pacific-readings-matter) quantify the effect of removing distant evidence from the principal survey.
