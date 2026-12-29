# Nisyros Upper Pumice

[Reported sites](../../inputs/nisyros-upper-pumice-reported.csv) · [Section register](../../inputs/nisyros-upper-pumice-phases.csv) · [Replay input](../../inputs/nisyros-upper-pumice-fitting.csv) · [Source and input hashes](provenance.json)

## Scope and decisions before fitting

The target is all primary airborne fallout of the Upper Pumice eruption (UP, UNP, UPN, N1, CA11). Count basal Plinian Unit A on land and undivided ash in water. Later airborne material can contribute to the latter. Keep the regional ties conditional. Exclude pyroclastic currents, debris, reworked beds, pre-Nikia activity, Lower Pumice, the intervening N2 and N3 eruptions and Yali. The northern rim in Longchamp et al. Fig. 3c is the principal vent hypothesis.

Expect a thick, narrow northern land sector, rapid initial thinning, a southwestern component in the POS513 survey and uncertain long northern reach. Check native geographic blocks and the outer quarter separately, including unscored folds, bounds and map support. Inspect the mapped core, continuation, closure and thicknesses at all sections across the three Atlas scales. Compare omission of every site, survey and minima, wider contact readings, alternate depths and correlations, the other panel, control sets, common registration shifts, station 51 and alternative vents. Flag changes above 20% in volume or maximum 1 or 2 cm reach, and any twofold change at a site. Use these contrasts to describe sensitivity without selecting a fit on held-out performance.

## Evidence and stratigraphy

This late Pleistocene eruption adds the Kos–Yali–Nisyros complex to the catalogue. [Wulf et al. (2021)](https://doi.org/10.1016/j.quascirev.2021.107285), Figs. 3–4 and supplements A–C, tie UNP to MT3 near Greenland Interstadial 16. Use their **57.1 ± 1.5 cal ka BP**. The Marmara sediment chronology uses radiocarbon, other tephra markers and alignment with NGRIP. The revised Lesvos sequence incorporates this tie, so the ages are dependent. The POS513 interpolation gives 57.0 ± 2.9 ka ([Kutterolf et al., Part 2](https://doi.org/10.1029/2021GC010011), §5 and Table 1).

[Longchamp et al. (2011)](https://doi.org/10.1007/s00445-011-0469-9), pp. 1340–41, restrict their station map to primary deposits. At Pali a paleosol separates LP below from UP above and a surge caps UP (Fig. 2). [Braschi et al. (2022)](https://doi.org/10.1016/j.lithos.2021.106574), [author manuscript](https://flore.unifi.it/bitstream/2158/1254714/1/Braschi%20et%20al_2021_Lithos%20reduced.pdf), Figs. 1–2 and §§2–3, identify initial, well-sorted basal **fall A**. The six northern sampling localities, photo at 6 and description of 6–8 m do not supply six local thicknesses. B–F include density currents, the lithic lag breccia D from caldera collapse and a dilute phreatomagmatic current F with probable reworked pumice. None gives another separately measured fall. The cores integrate whatever airborne pulses arrived, with no secure subunit boundaries. Retain their `undifferentiated_distal` scope, even where the local bed is complete. No offshore row proves `cumulative_all`.

[Dietrich (2018)](https://doi.org/10.1007/978-3-319-55460-0_3), Appendix 3.3, Figs. 3.80 and 3.89–95, describes basal 31a (a–c) as 0.5–8 m of fall and flow. The Plomos–Louros/Karanas and Kremares/Cape Katsouni logs label the tempting 4.5 and 3–5 m, and 4.5 and 2.2 m intervals as current deposits. Surges, possible stripping and 31b–c prevent a clean bound on fall. Fig. 3.95 mentions close-packed fallout high in this succession but gives no isolated bed thickness. Leave that possible contribution unresolved. Exclude 40–60 m valley fills and the separate metre-scale obsidian fall preceding the Nikia lavas.

### Northern outcrops

[Station ledger](outcrops.csv) · [Registration points](controls.csv) · [Original Fig. 3 and legend, PDF page 5](https://link.springer.com/content/pdf/10.1007/s00445-011-0469-9.pdf#page=5)

![UP01 to UP13 on the island and in the two registered survey panels](stations.png)

The two solutions in Fig. 3c–d show **one survey**. Each has nine crosses and four bold ring sites used for grain size. Read the black values in metres and multiply by 100. Red 2 and 5 are levels, Fig. 3a–b is LP, and Fig. 4 gives clast sizes in centimetres. The discussion counts 14 points across Figs. 3 and 4 for each eruption. I find only 13 labeled UP thickness stations per panel, including the easily missed 1 and 1.2. No position or reading for a fourteenth can be recovered. The map distinguishes three explicit minima (UP03–05) from ten unqualified primary readings. I infer partial and complete exposures respectively from that distinction and the reference section. Individual top and base descriptions are unavailable for most outcrops.

On 29 December 2026 I checked the two renderings against one another and reread the northern strips with Poppler at 720 dpi (x = 1030 and 3490, y = 3240, 1070 × 460 px). Both readings in west-to-east **c** order give `3, 5, >3, >5, >6, 3, 2, 1, 5, 3.4, 1.2, 2, 2` m. This was a self-check. On the native, unrotated 595.276 × 790.866 pt page, take x right and y down from the upper left. PyMuPDF raw character boxes with top in (320, 375) pt give x midpoints for + and °. Ink centres are 1.53 and 5.41 pt above their respective baselines. The coast paths (drawings 86 and 115) align by subtracting 246.756 pt from d's x. Pair by symbol, label and neighbours. UP05 and UP06 exchange x order, but the >6 ring and 3 cross are distinct. Use c throughout. Offsets are 0–116 m (largest at UP05, about one 3 pt mark). The shared labels and translated coast exclude extra stations or additional beds. UP07 and UP08 have similar x but distinct marks about 170 m apart. No thicknesses are added.

**Position replay.** In the [Dietrich WGS84 map](https://doi.org/10.1007/978-3-319-55460-0_3) ESM2, `Nisyros_Map_WGS84_160916.pdf`, use page 1, UTM 35N kilometre grid. Panel pixels X,Y = 4(x−54, y−310), clip (54,310,298,522) pt. Map pixels u,v use clip (460,264,2080,1684) at 0.7 px/pt. Origins are upper left, integer pixel indices, offsets 322 and 184 after raster rounding. Compute metres E = 511000 + ((u+322)/0.7−500.56)/0.188747, N = 4053000 − ((v+184)/0.7−290.24)/0.18898. Regress E,N on X,Y,1 by ordinary least squares over the nine fit headlands and bays.

```text
E = 510552.421 + 8.895908 X + 0.149574 Y
N = 4053317.96 + 0.165499 X − 9.332346 Y
```

UP01 (124.514,353.148) → (282.056,172.592) px → (513087.4,4051753.9) m → (27.146347° E,36.611209° N) using EPSG:32635 to 4326. The working scale is 9 m/px. Fit RMS/maximum are 117/230 m, eight excluded checks give 154/279 m (maximum at Mandraki west). The survey lies within the coastal network. All 13 land on [full GSHHG 2.3.7](../../../src/empirical_isopach/assets/shorelines/README.md) by Wessel and Smith, used for the overview. UP07 is close enough to the waterline to change sides within registration error. Keep the original picks. Printed decimals allow replay, with positional uncertainty of order hundreds of metres.

For UP I follow Dietrich’s northwestern source interpretation based on maximum pumice thickness and clast sizes. This motivates Fig. 3c's north-rim hypothesis (198.736,389.776 pt) → (27.176098,36.599286). Longchamp et al. favor the southern rim from dispersal geometry, plume height and wind estimates. Check 3d's south rim (402.222,458.096 pt before translation) → (27.159293,36.576060) and the [GVP volcano location](https://volcano.si.edu/volcano.cfm?vn=212050) (27.1553,36.5888).


### Southern Aegean · POS513

[Cast-by-cast decisions](stations.csv) · [PANGAEA deposit table](https://doi.org/10.1594/PANGAEA.937486) · [Glass data](https://doi.org/10.1594/PANGAEA.937662) · [Sedimentation data](https://doi.org/10.1594/PANGAEA.937494)

Join the [cruise list](https://www.pangaea.de/expeditions/events/POS513?format=textfile) by full event label. Of 57 gravity and three box deployments (12 multibeam tracks excluded), 49 match 159 entries. Eleven have no rows. Among the others, 43 lack CA11. No absence constraint follows. Normalize spaces and case in `Nisyros 1 (U. Nisyros)`. Six distinct deployments have one CA11 row each and matching glass. [Kutterolf et al., Part 1](https://doi.org/10.1029/2021GC010010), Table 1, §6.3.6 and Figs. 4a and 13, distinguish N1 from three older Nisyros beds at 52. The text repeats 52 in its list of six other cores. Count it once.

Event headers match ship positions within 1.1 m. The [Fig. 1b station check](../milos-firiplaka/README.md) compares the sample columns with the nearest plotted symbol. `MapOffset_km` spans 0.24–1.26 km for these six. Symbol proximity alone cannot identify a cast. As in the [independent cruise reconstruction](../Minoan/occurrence-review/poseidon.md), 34 and **51** show major sample/header conflicts. At 51 the map and sample row place the core at 36.282° N. The event fix is 36.615237° N, 36.98 km north. The latter gives a GEBCO depth of about 307 m against the ship's 296.7 m, versus 760 m at the southern position. The 88 min 39 s until deployment 52 imply minimum speeds of 3.06 versus 10.77 knots before allowing for coring. Use the event position and test the alternative.

| Core | Depth below seafloor (cm) | Decision |
|---|---|---|
| 41 | 359–361 | Complete internal ash, 2 cm. |
| 45 | 484.5–516 | Complete. Preserve the tabulated 32 cm. The decimal comma yields 31.5 by subtraction. |
| 46 | 139–146 | Complete, 7 cm in the deposit table, consistent with Table 1 and the glass interval. Alternate spans 138–149 and 135–146 imply 11 cm. |
| 51 | 200–225 (CC) | Partial. The catcher designation and printed >25 preserve a minimum. |
| 52 | 153–161 | Complete, 8 cm in §6.3.6 and the deposit table. The narrower 156–160 glass interval covers part of the bed. Omit reworked N1 above YA1. |
| 53 | 535–559 (CC) | Partial, >24. The deposit table, glass and Table 1 agree on the start. The alternate 544–559 label would give a 15 cm minimum. |

Use the two-sided interior beds as recovered where no truncation is shown. Keep the alternate labels in Part 2 Fig. 4a and the sedimentation table as checks. Part 2 §6.6 reports 13 marine cores and a 2–53 cm range. I cannot match all 13, or assign the 53 cm maximum to a specific primary log. Neither endpoint generates a station.

### Northern Aegean and Lesvos

[Log measurements](bands.csv) · [Aksu et al. (2008), Figs. 2–3 and supplementary tables](https://doi.org/10.1016/j.margeo.2008.04.004) · [Original log with legend](../Campanian-Ignimbrite/occurrence-review/aegean/figure3.jpg) · [Previous scale check](../Campanian-Ignimbrite/occurrence-review/aegean/README.md)

In Supplementary Table 1 (31 samples), match the three pure white ashes by core and laboratory ID. In order MAR03-2 N2, -28 A3 and -49 N14, the uncorrected sample depths are 511, 342 and 256 cm. Table 2 gives mean SiO₂ of 77.69, 77.54 and 77.43 wt%. N2 here is a **sample**. The first two carry δ, the third is unassigned. Retain them conditionally on the δ/UNP correlation (Wulf Figs. 1 and 3), with weakest support at N14. Overlapping rhyolite glass fields limit discrimination. Do not transfer readings to -3 or -27 on the strength of grouped summaries. G5 and A5 are γ and A6–8 brown ε. The other samples have different correlations, character or no supporting tie.

Use [Duman et al. (2026)](https://doi.org/10.1007/s00445-026-02028-x) SI3 rows 200 and 113 ([crosswalk](../Minoan/occurrence-review/duman-crosswalk.csv)) for -2 and -28 and [RESET](https://intchron.org/reset/record/MAR03-49) for -49. On the 531 × 451 Fig. 2, x = 14–488 spans 22–30° E and y = 126–426 spans 40–36° N. These fixes project near (273,271), (193,200), (243,166) against approximate station centres (274,274), (195,199), (244,169), within marker width. In the crowded 48–49 pair, use the core ID. This regional map cannot refine the registered fixes.

![Sampled grey levels at the mapped bands for N2, A3 and N14](contacts.png)

Fig. 3 labels the sheets themselves. Depths in the supplementary table are uncorrected and differ from displayed depth, especially at A3. Use neither depth differences nor sampling windows. The native 669 × 456 JPEG, upper left pixel (0,0), places 0–11 m at rows 81–435. Across x−3 to x+3 inspect median grey levels and the two boundaries around the fill. A3 spans rows 213–218, so one pixel per edge gives (5 ± 2) × 1100/354 cm or **9–22 cm** rounded outward. At N2 (255–257) and N14 (162–164, less distinct lower edge), each spread reaches zero at its shortest. Keep **≤13 cm** alone. A second visual check against the unmarked logs and row profiles gave the same picks. These are bounds on a plotted width. They assume a scaled log, identifiable contacts and primary sedimentation. Mud above and below each internal band motivates local completeness. Correlation, compaction and possible sediment focusing remain unresolved. Test wider bounds, caps and omission.

At Megali Limni, [Margari et al. (2007)](https://doi.org/10.1016/j.jvolgeores.2007.02.002), Figs. 1–2, and [RESET QUEST518/108](https://intchron.org/doi/10.1016/j.jvolgeores.2007.02.002) show visible pure ML-4 in ML01 at 11.945 m with a 0.11 m span. Wulf Supplement C places its contacts at 1189–1200 cm, supporting **11 cm complete**. Use the lake fix (26.3309,39.1025) with lake-scale uncertainty. ML00 is a separate nearby sequence. Keep the ML01 bed once. Treat placeholder 9999 as missing. ML-1 and ML-2 belong to Cape Riva and Campanian, ML-5 and ML-6 to P-11 and Kos Plateau Tuff under the revised chronology. ML-3 (1033.5–1050 cm) is a different horizon. Its chemical similarity and unusual sediment accumulation (Wulf Fig. B2) allow redistribution or a second event. Fig. 4d explicitly ties ML-4 to MT3. Test replacing ML-4 with the ML-3 width and treating ML-4 as a cap, never adding the two.


### Search limits and remaining leads

On 29 December 2026 I searched by deposit and by receiving basin using Crossref, DataCite, publisher and archive records, references, PANGAEA, RESET and available paper holdings. English terms included Upper Nisyros Pumice, Hardiman, Longchamp, Volentik, thickness, ash, peat, lake, core, Marmara, Kos, Datça and 57 ka. Other searches included Νίσυρος ανώτερη κίσσηρη, γεωλογικός χάρτης Νισύρου, τέφρα πυρήνες λίμνη τύρφη Θεόπετρα Λέσβος γεώτρηση Αιγαίο, Nisiros Üst Pomza, Marmara Denizi tefraları sondaj karot Ege çökelleri, and MC27 tefra pomici ceneri sedimenti Mar Egeo Vinci. Search results and abstracts served as leads. I traced measurements to tables, sections and individual symbols.

* The Longchamp appendices give reconstructions. Publisher, Figshare DOI, OpenAIRE and author/data searches yielded no coordinate or measured thickness table. Some repository routes, including UNIL and HAL, were unavailable. [Hardiman (1999)](https://doi.org/10.1144/GSL.SP.1999.161.01.06) gives a northerly interpretation but I could not recover a distinct survey from his 1–7 m isopachs. TR172-26 at ~133 cm is associated with Lower Pumice. The 8 m vent value and 7 cm at 120 km discussed for [Limburg and Varekamp (1991)](https://doi.org/10.1007/BF00278207) are assumptions.
* [Tomlinson et al. (2012)](https://doi.org/10.1016/j.jvolgeores.2012.07.004), Figs. 1–2, supplement and [RESET](https://intchron.org/doi/10.1016/j.jvolgeores.2012.07.004), locate the Aspri Ammos–Emporios, Pali and Panagia Thermiani samples (NYS65/85/91, 2/68, 98/111). These are compositional checks, including surge 111, without individual fall widths. Keep the Lower group (48, 6, 59, 100, 112, 110) separate.
* [Vinci (1985)](https://doi.org/10.1016/0025-3227%2885%2990165-3) MC27 is represented at 301–307 cm in Wulf Fig. 3. Lacking the original contact log, keep this sample interval for sensitivity only ([position, row 87](../Minoan/occurrence-review/duman-crosswalk.csv)). [Theopetra](https://doi.org/10.1016/j.quascirev.2014.05.027) [OxT4227](https://intchron.org/reset/record/Theopetra) is a bag sample of OxT4017 at 2.85 m. Its 0.02 m window does not demonstrate a bed width. MT3 samples MRS-CS18-5 and MRS-CS27-17 at 42.5 and 60 cm yield glass analyses, with no separable cryptotephra thickness. [Tenaghi Philippon](https://doi.org/10.1016/j.quascirev.2018.03.011) gave no measured equivalent. The [Syrna study](https://doi.org/10.12681/eadd/61997) leaves the relationship of M-15-211/221 to this eruption unresolved.
* In the [Expedition 398 chemical supplement](https://doi.org/10.14379/iodp.proc.398.206supp.2026), S3–16, screen numeric average rows against the Part 1 Table 1 CA11 fields. Compare V, N, T (K₂O, SiO₂, CaO), AK/AM, AH/AI, AM/AR (Ba/Ce, Zr/Nb, Ce/Gd), rounded to one decimal, with 4.3–4.6, 77.0–77.3, 0.8–0.9, 12.0–13.3, 4.5–7.9 and 23.2–29.4. Of 1,395 averages with major elements, 1,009 allow all three ratios and none match all six. This narrow search can miss real correlatives. No hole, sample length or nondetection from this screen enters the register.

Priorities are the original Hardiman and Longchamp field sheets, the MC27 log, independent correlation and scaled photographs of the δ bands, and the complete Part 2 station list.

### Local visual replay

The diagrams above use measured coordinates and grey profiles. Rights to redistribute the article plates were not established. To inspect the source at every ID, save the linked Longchamp PDF locally and run this from the repository root with PyMuPDF and Pillow. Check the PDF against [provenance](provenance.json). The temporary folder contains the unmarked page, paired numbered overlay and two neighbouring views per ID at 720 dpi, plus unmarked Aksu crops. View the labels on the unmarked copy. The pointers mark only position. Use `python -m pytest -q tests/test_phases_schema.py -k nisyros` to check conversions and `python -m benchmarks.minimum_fit_inputs --direct-sections nisyros-upper-pumice` for the section join.

```python
import csv, hashlib, json, tempfile
from pathlib import Path
import fitz
from PIL import Image

root = Path("data/audits/nisyros-upper-pumice")
source = Path("s00445-011-0469-9.pdf")
hashes = json.loads((root / "provenance.json").read_text())["source_sha256"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes["10.1007/s00445-011-0469-9"]
out = Path(tempfile.mkdtemp())
print(out)
doc = fitz.open(source)
page = doc[4]
scale = fitz.Matrix(10, 10)
page.get_pixmap(matrix=scale).save(out / "page.png")
marks = []
for row in csv.DictReader((root / "outcrops.csv").open()):
    for panel in "cd":
        x, y = [float(row[panel + axis + "_pt"]) for axis in "XY"]
        label = row["EvidenceID"] + panel
        view = fitz.Rect(x-16, y-13, x+16, y+13)
        page.get_pixmap(matrix=scale, clip=view).save(out / (label + ".png"))
        marks.append((label, x, y))
for label, x, y in marks:
    i = int(label[2:4])
    tx = (62 if label[-1] == "c" else 309) + 15*i
    ty = 310 if i in (4, 5, 7, 10, 11, 13) else 378
    page.draw_circle((x, y), 2, color=(0, .4, .9), width=.35)
    page.draw_line((tx, ty), (x, y), color=(0, .4, .9), width=.25)
    page.insert_text((tx-5, ty-1), label, fontsize=4, color=(0, .3, .8))
page.get_pixmap(matrix=scale).save(out / "positions.png")
log = Image.open(root.parent / "Campanian-Ignimbrite/occurrence-review/aegean/figure3.jpg")
for row in csv.DictReader((root / "bands.csv").open()):
    x, y = int(row["X_px"]), int(row["Top_px"])
    card = log.crop((x-18, y-28, x+43, y+28))
    card.resize((610, 560), Image.Resampling.NEAREST).save(out / (row["EvidenceID"] + ".png"))
```


## What the reconstruction resolves

[Case and holdouts](../../../eruptions/nisyros-upper-pumice/README.md) · [Whole field](../../../docs/sections/nisyros-upper-pumice.json) · [Phase fields](../../../docs/phases/nisyros-upper-pumice.json) · [Sensitivity runs](sensitivity.csv)

**Use Single for whole-deposit volume.** Section-based Steered Phase Shapes gives 4.082 km³ inside the 13.45 cm join and 8.734 beyond, **12.816 km³ bulk** with 68.2% extrapolated. Quadrature gives 12.81594. This is far larger than Longchamp's 0.1–0.5 km³ south-vent estimates from proximal data. It is smaller than Kutterolf's 16.6 km³ bulk estimate combining marine and land evidence. The methods share observations and differ in offshore coverage. No literature contour or volume sets the fit.

* At island, cruise and regional scales (about 7, 105 and 820 km across), I checked the three signed relief tiles, site symbols, levels, closure and reach. The single field has nine closed, vent-connected loops from 2 to 512 cm with no counted reversals. The outer line includes 21/23 (outside are P41-1 and N14), the innermost just one. Maximum reach turns from 1.79 km towards 290° at 512 cm to 372 km towards 312° at 2 cm. The widest empty bearing interval spans 117–208° from P52-1 to P41-1. A smooth northwest lobe cannot resolve the nearshore gradient, the southwest flank and distant north equally well.
* UP04 and UP05 fit at 340 and 347 cm against minima of 500 and 600. UP08 fits at 334 against 100. Both catcher minima and both upper limits are satisfied. At P41-1 the fit gives 0.57 against 2 cm. At A3 and ML-4 it gives 2.48 and 2.34 against 9–22 and 11 cm. Good enclosure therefore coexists with poor local agreement.
* The Atlas opens on **Joint**, which maps only A. Its 1.262 km³ includes 1.201 km³ (95.1%) beyond the 1142 cm join, based on one bracket. It falls below the soft 6.41–25.63 km³ range. A has only 66° of direct angular support. The 1024 cm loop encloses 12/13 A stations, missing UP13. Even the lowest fitted A thickness on land exceeds the largest unqualified reading. Joint draws the same component over 12 levels down to 0.5 cm, enclosing just 16/23 sections at the floor. No additional component can be isolated from the ten undivided beds. Do not add these two views, infer a residual volume by subtraction or equate either to a full sequence.
* I checked all site names, identifiers, bounds, cited rows, downloads and the section-to-source join. Both volume curves reproduce the published totals and map predictions at station positions agree with the signed values to within 0.04%. Crowded local marks require zoom or site search.

### Held-out evidence and dependence on the field choices

The four spatial test sets are P41/46/45/53/52, UP01/02/03/04/06/09, UP05/07/08/12/13 with P51, and the three MAR03 sites plus ML01-4 and UP10/11. The outer quarter combines the four northern cores with P41/46. The methods and choices were fixed before scoring. These are development checks. For measured thickness, whole-field mean absolute natural-log error rises from 0.920 to **1.365** across blocks (15/15) and 1.682 to **3.219** distally (3/3) when the segmented continuation replaces the fitted profile. Mean block shortfall on minima is 0.533 (5/5), upper violations are zero (2/2 each design), and the lone interval misses by 7.127 and 6.902 log units respectively. There are no distal minima. Joint scores only 11/15 block measurements and 3/5 minima because holding out the second block loses package support. Its block error is 3.485 against Single 1.684 on matched measurements, with 8.060 against 3.219 distally. Only 6/10 exact A readings and 1/3 A minima score by block. Treat the long tail as highly uncertain.

The [52-run table](sensitivity.csv) uses the registered phase CSV, accelerated `joint_sps.evidence.reconstruct`, and the Single segmented component's maximum crossings at 1 and 2 cm. For each run compare Single at all 23 **original** positions, including withheld ones. The largest factor is the greater of the two prediction ratios. Flags use the thresholds above. Blank Joint indicates insufficient separate support. These are changes of evidence with complete refits, separate from the fixed prediction tests. Their spread has no probability interpretation.

| Contrast | Result for Single |
|---|---|
| Omit one site at a time | 6.02–16.78 km³. Omitting A3 or ML-4 cuts the estimate to 6.02 or 7.10. Omitting P41, P46 or the N2 cap raises it above 16. |
| Omit groups by ID as listed | Removing all four northern cores cuts the estimate to 1.38 and maximum 2 cm reach from 372 to 86 km. Dropping just the MAR03 group gives 7.99. Dropping all six POS513 casts gives 23.31. Dropping the five minima gives 9.72. |
| Re-register all outcrops from d, exchange fit and check controls including the vent, or move land stations 280 m in each cardinal direction | 12.33–13.14 km³. The south rim gives 12.69 and the GVP position 12.84. Joint is more vent-sensitive (1.43 and 0.87). |
| Use the six sample-table fixes including southern 51 | 10.22 km³. The largest prediction change is a factor of 4.4 at P41. |
| Widen MAR03 edges to ±2 px (≤19, 3–28, ≤19) or use only the original ceilings | 9.58 or 5.98 km³. Treat ML-4 alone as a cap and the result is 6.74. Substitute the 16.5 cm ML-3 thickness instead and it is 15.27. |
| Shorter P52/P53 (4, >15), older P46/P52 (11, 4), alternate log P45/P46/P53 (31.5, 11, >15) | 15.77, 16.86 and 15.08 km³. Adding MC27 as if the full sampled 6 cm were primary gives 18.24. These assumptions are for comparison only. |
| Reclassify all island logs as partial (`catcher-only`), or erase the A distinction by assigning land to ALL (`without-A`) | 13.21 or 12.82 km³. The latter no longer supports a separate phase map. |

The long northern reach depends on the interpretation of two distal bands in particular. The sensitivity to their inclusion is much larger than the effect of changing the vent or registering the island again.
