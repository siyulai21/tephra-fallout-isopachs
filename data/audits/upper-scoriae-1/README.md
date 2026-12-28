# Upper Scoriae 1 on Santorini

The [Anafi Basin audit](anafi.md) adds a 7 cm bed at U1592A, bringing the survey to **43 sections**. See the [updated estimates and holdouts](../../../eruptions/upper-scoriae-1/README.md). The figures below describe the earlier survey.

## Earlier survey

The two pumice falls of **US1-A** bracket an ash surge. At one quarry face the photograph preserves at least 75 cm of lower fallout and 25 cm of upper fallout. Across most of the island only the lower fall has a mapped depth. Offshore, a single buried bed may record several pulses. The reconstruction therefore combines 36 local minima, five measured beds and one ceiling.

[Case and maps](../../../eruptions/upper-scoriae-1/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#upper-scoriae-1) · [Reported depths](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/upper-scoriae-1-reported.csv) · [Fit input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/upper-scoriae-1-fitting.csv) · [Phase table](../../inputs/upper-scoriae-1-phases.csv) · [Hashes and counts](provenance.json)

![Fall depths on Thera and Aspronisi. The red squares indicate quarry sections.](rim.png)

## Event and field interpretation

The [Wulf et al. (2020) marine chronology](https://doi.org/10.1016/j.earscirev.2019.102964), Table 2 and §6.10, puts lower X-1 just above sapropel S3 at **80.8 ± 2.9 ka**. This interpolated age lies between the Youngest Toba and Aso-4 events, in a sparsely sampled interval of the previous catalogue. Santorini is already well represented. The addition extends coverage of large andesitic fallout in that interval.

[Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), §2.b.4, pp. 112–114 and Figs. 11 and 13a, distinguish two pumice beds separated by cross-stratified base-surge ash. We use local names **US1-L** for pumice between the surges and **US1-U** for pumice above the second surge. Both belong to US1-A. Exclude both ashes, the breccia, surge and scoria flow of B, the spatter-rich flow lag of C and the thin flowage cap D. The 3 m at Cape Balos in the field appendix refers to agglomerate. Sections in Fig. 8 are generalized at metre scale, lump A or omit thin beds and repeat named localities. Fig. 9 shows the member as a whole. Neither supplies further isolated fall depths.

Keep older Vourvoulos and M9, the Megalo Vouno cone and [Upper Scoriae 2](../upper-scoriae-2/README.md) distinct. The older term *Upper Scoriae bank* spans parts of two eruptions (Druitt Table 2). The Skaros unconformity locally truncates the sequence. No uniform upper-bed correction applies.

## Land sections

### Rim survey

The [33 labelled marks](marks.csv) come from the middle right panel of Druitt Fig. 11, p. 109. The caption gives cm and the text on p. 112 specifies the **lower** pumice fall. The two white ashes have base-surge structures and are outside this measurement. Use 32 readings as complete measurements of L and as minima for the eruption. There is no demonstration of upper-bed absence at those points. Even if some plotted depths include both falls, keeping them once as floors avoids adding the upper bed twice. No readable local constraints come from the labelled dashed contours, blank areas or stippled source disk.

- Follow the leader tips clockwise. The northern 48 lies next to a curve but has its own solid dot and upright number. The joined marks south of 83 carry 79 on the right, 77 on the left and 80 on the diagonal. Continue to 60 on the left.
- Near Akrotiri read 140 on the downward leader and 180 on the upward one. Keep the long diagonal to 200 separate from the southern 175. Four close leaders run to 173, 170, 163 and 158. The separate 170 on the south shore belongs to D29. Only one point on Aspronisi has 24. No point in this panel has a second per-phase map to overlay.
- I checked each pick again at larger scale and recorded both passes. The numeric readings agree. The densest groups have joined symbols, with uncertainty in both centre and label assignment. See the swaps and cluster exclusions below.

On the unrotated 2,424 × 3,469 page image from PDF p. 15, crop 680 × 790 from (1550, 1000). Use x right, y down and pixel centres at half integers. The [ten control points and nine checks](controls.csv) use the same [shore landmarks](../vourvoulos/README.md#registration-and-limits) as the adjacent members. Fit longitude and latitude separately by least squares on (x, y, 1) against posts of [Copernicus GLO-30](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_E025_00_DEM/Copernicus_DSM_COG_10_N36_00_E025_00_DEM.tif). Longitude is 25 + column/3600, latitude 37 − row/3600. At 89,580 and 110,970 m per degree the radial RMS errors are 79 m on the ties and 180 m on the checks, largest 441 m at Akrotiri. D01 at (477.5,268) maps to 25.4366337° E, 36.4309799° N. A typical 8-pixel symbol spans about 210 m. The decimals preserve the computation.

D26 initially falls on water at column 1311, row 2281. Apply a single translation to the four joined western marks D24–27, three DEM posts east and five south (171 m). D26 is then at (1314,2286) on the cape. This preserves the relative spacing of the group. All final posts have positive heights. The generalized GSHHG line places the tiny Aspronisi islet differently (D33 is 172 m outside it, 57 m above sea level in the DEM). Preserve the original position there. Use modern topography for registration only. The centre of the stippled disk at (380,366) projects to 25.40753° E, 36.40831° N. Round to **25.408° E, 36.408° N** as an inferred Kameni Line vent proxy.

### Two falls on one face

Druitt Fig. 13a explicitly identifies the two P beds and two A beds. Read the section in the quarries above Cape Katothera. On the 2,409 × 3,568 raster of PDF p. 19, the 50 cm bracket has cap centres y = 809.5 and 1014.5. At x = 400 take inner vertical spans y = 538–848 for L and y = 310–415 for U. The photograph cuts off U. At 50/205 cm per pixel these represent about 75.6 and 25.6 cm. Round both down to 5 cm steps. Keep **≥75 + ≥25 = ≥100 cm** at KAT. These are approximate local minima from an outcrop photograph with uncertain perspective. Neither white ash nor the underlying dark deposit contributes. No extension of the cropped top is assumed.

Locate KAT independently with Fig. 2, p. 97. Take the 2,429 × 3,563 raster from PDF p. 3. With Pillow's thumbnail to 960 × 1430 (preserve aspect), take a window starting at (225,115). Regress the same ten control post positions on the following displayed coordinates in ledger order, using the values directly.

```text
231 39    181 123   324 65   514 313   511 458
384 573   131 481   103 116  131 299    53 259
```

The cape label points to (343,280). Use (351,280) just inland in the quarry belt. The proxy projects back to (458.4,342.5) on Fig. 11, **5.2 pixels or about 135 m** from D02. Its 80 cm fits the photographed lower bed within contact uncertainty. Suppress D02 as a possible repeat. The section sum uses only Fig. 13a. Test the map mark instead of the photo, never both. The precise face and the match remain uncertain.

[Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), Table S1-1 and Figs. S1-1f and S1-18a, locate SAN15-11 and SAN15-12 at 36°24′31.22″ N, 25°25′55.38″ E in Phira Quarry. Count only the **150 cm** main dark fall (their USC1-A2, between the two surges, hence L). They explicitly place the 20 cm pumiceous USC1-A1 sample inside the lower surge. No separate U depth is given. The GPS fix is 553 m from KAT and 242 m from D03. The latter is an anonymous 82 cm mark. Keep the distinct depths at separate positions, with a group omission test for possible quarry overlap.

### Reproduce the numbered checks

The [original paper](https://doi.org/10.1017/S0016756800006270) is needed locally. Set `PAPER` to an authorized copy matching the recorded digest. From the repository root, run this Python block with Poppler, Pillow and NumPy. It produces a numbered full page and a raw and marked detail for every candidate, including D02. Keep those pages local. Only the independent drawing and factual ledgers accompany the release.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/upper-scoriae-1")
out = Path("results/upper-scoriae-1-plate")
out.mkdir(parents=True, exist_ok=True)
pdf = Path(os.environ["PAPER"])
sources = json.loads((audit / "provenance.json").read_text())["source_sha256"]
assert hashlib.sha256(pdf.read_bytes()).hexdigest() == sources["10.1017/S0016756800006270"]
subprocess.run(["pdfimages", "-f", "15", "-l", "15", "-png", pdf, out / "plate"], check=True)
im = Image.open(out / "plate-000.png").convert("RGB")
assert im.size == (2424, 3469)
overlay = im.copy()
draw = ImageDraw.Draw(overlay)
def rows(name):
    with (audit / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
controls = [r for r in rows("controls.csv") if r["Role"] == "fit"]
design = [[float(r["MapX"]), float(r["MapY"]), 1.] for r in controls]
posts = [[25 + int(r["DEMCol"])/3600, 37 - int(r["DEMRow"])/3600] for r in controls]
matrix = np.linalg.lstsq(design, posts, rcond=None)[0]
for i, r in enumerate(rows("marks.csv")):
    x, y = float(r["MapX"]), float(r["MapY"])
    ll = np.array([x, y, 1]) @ matrix
    assert np.max(abs(ll - [float(r["AffineLon"]), float(r["AffineLat"])])) < 5.1e-8
    if 24 <= int(r["Mark"][1:]) <= 27:
        ll += np.array([3, -5])/3600
    assert np.max(abs(ll - [float(r["Lon"]), float(r["Lat"])])) < 5.1e-8
    x += 1550
    y += 1000
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    tx, ty = 2110, 1240+i*26
    if 15 <= i <= 20:
        tx, ty = 2010-(i-15)*24, 1720
    if 21 <= i <= 26:
        tx, ty = 1665, 1460+(i-21)*23
    if 27 <= i <= 31:
        tx, ty = 1738+(i-27)*30, 1710
    if i == 32:
        tx, ty = 1665, 1410
    a,b = int(x)-105, int(y)-65
    crop = im.crop((a,b,a+245,b+287))
    label = r["Mark"]+"  US1-L  "+r["Read_cm"]+" cm    "+str((x-1550,y-1000))
    card = Image.new("RGB", (980, 630), "white")
    card.paste(crop.resize((490,574),0),(0,40))
    pen = ImageDraw.Draw(crop)
    pen.ellipse((x-a-6,y-b-6,x-a+6,y-b+6), outline="red")
    card.paste(crop.resize((490,574),0),(490,40))
    ImageDraw.Draw(card).text((10,12),label+"   "+r["Decision"],fill="black")
    card.save(out / (r["Mark"] + ".png"))
    draw.ellipse((x-5, y-5, x+5, y+5), outline="red")
    draw.line((x + (6 if tx>x else -6), y, tx, ty), fill="#1577bb")
    draw.text((tx, ty), r["Mark"], fill="#123457", anchor="rm" if tx<x else "lm",
              stroke_width=2, stroke_fill="white")
overlay.save(out / "marked.png")
```

## Eight marine beds

All eight are undifferentiated. The correlations identify the eruption more securely than any one pulse. A complete section here means that the logged local bed appears intact. Its thickness can still include compaction or admixture. No marine bed is partitioned into L and U.

### POSEIDON 513

Compare CA15 in [Kutterolf et al. (2021), Part 1](https://doi.org/10.1029/2021GC010010), pp. 21–22 and Table 1, with [Part 2](https://doi.org/10.1029/2021GC010011), Table 1 and Fig. 7b. The [station ledger](stations.csv) reconciles the 57 gravity and three box cores in the [deployment register](https://www.pangaea.de/expeditions/events/POS513?format=textfile) with all 159 rows in [Table 3](../../sources/minoan/pangaea_937486.tsv). Eleven deployments lack a table entry. Of the 49 with entries, 42 have no CA15 record or other candidate, one has a disputed figure label, and six supply constraints. Silence provides no limit.

Adopt the station positions in Table 3. Offsets from deployment fixes for these six are 0.6–16.5 m. Use the second drops at 8 and 30. Check Part 1, Fig. 1b with page 3 coordinates in points from top left. Longitudes 25° and 27° E lie at x = 197.28 and 428.36, latitudes 37° and 36° N at y = 398.52 and 513.20. Approximate distances to the nearest green station ink are 0.46–3.45 km at 89.5 and 111.1 km per degree. The largest is P40 at the clipped bottom edge. The map checks the regional pattern. The register distinguishes the casts.

Use the authors' explicit ash thickness after their screening for reworking. Compare [glass averages](https://doi.org/10.1594/PANGAEA.937662), [individual analyses](https://doi.org/10.1594/PANGAEA.937655), [age data](https://doi.org/10.1594/PANGAEA.937494) and [density samples](https://doi.org/10.1594/PANGAEA.937493). Chemical subsamples can cover only part of a layer. Five internal discrete beds have finite limits, explicit thicknesses and no truncation flag, supporting complete local sections. All depths below are cm downcore.

| Section | Adopted cm | Evidence and alternatives |
| --- | ---: | --- |
| P08-2 | 13 | 709–722 in both inventories. The only distant western constraint. |
| P30-2 | >3 | Table 3 explicitly gives >3.0 at 447–450, also a density interval. Glass averages and age data use 427–440, individual shards include 425–430. The narrative gives 412–447 immediately below US2 at 407–412. Preserve the published minimum as partial. The 3–32 cm regional range supplies no 32 cm station. |
| P37-1 | 26 | 206–232 in both inventories. |
| P39-2 | 12 | Explicit thickness. The 507–518 endpoints span 11. Glass comes from 508–514. |
| P40-1 | 20 | Prose gives 385–405. Both table and chemistry labels use 385–403. |
| P46-1 | 5 | 182–187 agrees with age and glass data. The prose gives 173–185. |

Part 1 Fig. 3c labels 286–293 in core 14 as US1. The caption and tabular evidence do not substantiate that reading. The inventory places Minoan at 41–53, Cape Riva at 149–192 and the much younger Campanian Ignimbrite at 300–305. US1 would have to lie below the latter in an intact sequence. Exclude that label pending a corrected log and glass tie. No series of competing depths is added together.

### METEOR KL49

Wulf et al. §§4.2.1, 6.9–6.10, Table 2 and Figs. 1, 9 and 10b identify the **lower** dark lapilli of X-1 immediately above S3 at 663.5–668.5 cm. Their position at 36°08′46.2″ N, 25°33′51.6″ E is about 35 m from [M40/4 cast 65](https://www.pangaea.de/expeditions/events/M40/4?format=textfile), SSE of Santorini. Keep the published core fix. Both contacts are logged, so count the bed as complete. The predominantly andesitic material may contain a minor mafic Megalo Vouno component. Use **≤5 cm** for preserved US1 alone. Compression or erosion could make the original fall thicker. Check the result with KL49 removed and with the full thickness assigned to US1.

The upper black sand at 660–663.5 cm has a tentative US2 attribution and is excluded here. Two 1–2 mm ashes within S3 at 679 and 680 cm (83.54 and 83.8 ka) are separated by sediment and may be precursors. Neither has a secure link to the event.

### IODP U1593A

Use Hole A at 36°34.5103′ N, 25°24.8765′ E in [Expedition 398, Table T1](https://doi.org/10.14379/iodp.proc.398.107.2024). Recovery in 5H was only 2.47 of 9.5 m (26%). [Metcalfe et al., supplement v5](https://doi.org/10.1130/GEOL.S.31093381.v5), S6, assigns US1 from 5H-1W 75 to 5H-2W 129 cm. S9 row 34 gives 1.36 m at 33.95 m. S4 rows 272, 286, 303, 317, 332 and 349 sample 1W 76–77 and 2W 25–30, 46–55, 90–95, 94–104 and 115–116. These windows overlap. They check the correlation only.

Fig. S5 p. 5 shows the bed ending around 118–120 in section 2 and no reworking designation within it. Fall-in at the top of section 1 is outside the bed. Read the lithology in S1 rows 68–77 and retain only ash and lapilli.

| Section | Retained intervals (cm) | Removed ooze including tuffaceous ooze (cm) |
| --- | --- | --- |
| 5H-1 | 75–78 | 78–82 |
| 5H-2 | 0–14, 14–40, 40–51, 88–104, 111–118 | 51–88, 104–111, 118–148 |

This yields **3 + 51 + 16 + 7 = 77 cm** in one partial core. Low recovery, interruptions and the uncertain base warrant a floor. Neither the 125 cm photographic envelope nor the 136 cm correlation interval is a net ash depth. No further US1 assignment appears in S6 for U1590A, U1590B or U1593B.

## Search and outstanding evidence

On 27 December 2026 I searched the field papers and their cited core studies, Crossref, OpenAlex, DataCite, the available paper library and expedition supplements. Queries combined Upper Scoria(e) 1, USC1, US1-A, CA15, X-1, S3, ages and station IDs with thickness, quarry, marine core, borehole, lake, peat and bog. Regional terms included Σαντορίνη, Θήρα, σκωρίες, τέφρα, πυρήνες, γεωτρήσεις, λίμνη and τύρφη, Turkish Ege Denizi, tefra, karot, gölü and turba, Italian tefra, carote and Mar Ionio, and German Santorin, Asche, Ägäis and Bohrkern. Some index requests were rate limited. Searches by core and paper title continued separately.

- Wulf Table 2 and the [LC21 chronology](https://doi.org/10.1016/j.quascirev.2015.04.005) provide no additional identified thickness at LC21 or KL51. The [older Kos marker](https://doi.org/10.1016/j.quascirev.2023.108054) is separate. No defensible US1 bed emerged in the Tenaghi Philippon peat, Ohrid, Lesvos, Gölhisar or the Greek borehole searches.
- Wulf Fig. 10b and Table 3 point to [Aksu et al.](https://doi.org/10.1016/j.margeo.2008.04.004) about 200 km NNE, [Vinci](https://doi.org/10.1016/0025-3227(85)90165-3) to the NW, McCoy south of Crete, and Hardiman and Schwarz on double X-1 beds. I could not verify both station and US1-specific boundaries there. The Ionian X-1 correlation with Y-9, Stromboli Petrazza and TM-21 at Lago Grande di Monticchio makes the alias alone unsafe.
- Full text retrieval for [Mellors and Sparks](https://doi.org/10.1007/BF00280225) and Aksu failed at the publishers. Recovering separate upper-fall depths, checking the P30 and P46 logs, resolving the IODP basal interval and finding additional western and southern cores would most improve the reconstruction.

## Reconstruction and checks

The 43 phase rows collapse to 42 independent locations. Six sections are complete and 36 partial. The latter include 34 land sections, P30-2 and U1593A. Among phase rows there are 37 partial and six complete. Fit each site floor at its stated depth, preserve the KL49 ceiling and score withheld floors by the probability of exceeding them. The five finite POS measurements alone test predictive coverage.

Only US1-L has enough independent locations to fit a separate package. The phase publisher found just this one supported unit. The single US1-U floor at KAT stays in the joint evidence table and in the KAT total. It cannot support a second spatial surface. The whole-eruption field is the only map presented.

### What the maps support

The [Steered Phase Shapes reconstruction](../../../eruptions/upper-scoriae-1/README.md) gives **12.811 km³ bulk**, with 2.797 km³ inside 13.45 cm and 10.015 km³ (78.2%) in the anchored segmented exponential. The spatial integral agrees within 0.000002 km³. Only 18.6% of the anchor perimeter lies inside the site hull. The extended-perimeter screen retains 16 ranks and uses the outer nine for the initial slope. A single exponential over one doubling gives 14.26 km³. The proximity to Kutterolf Part 2's 13.0 km³ bulk (9.8 km³ dense rock equivalent) provides little independent reassurance because both reconstructions draw on the POS cores.

- **Full view.** The 4 cm line encloses 39 of 42 sites. It misses P08-2, P39-2 and P46-1 with 13, 12 and 5 cm observed. At those three stations the segmented continuation lowers the gridded medians from 8.11, 8.59 and 7.18 to 3.24, 3.84 and 2.45 cm. The six displayed levels close smoothly. The 292 km reach at 206.5° passes Crete with no control near the tip. The 8 cm contour extends 214 km but misses four thicker beds to the west and east. The largest gap in station bearings spans 87.6° and accounts for 0.828 km³.
- **Intermediate.** The 16 cm line leaves out the 26 and 20 cm beds P37-1 and P40-1. It includes KL49 with a 5 cm ceiling against 16.6 cm predicted. The 32 and 64 cm lines miss U1593A to the north. The fitted median there is about 18 cm. The smooth field underrepresents the contrast between eastern beds, the northern floor and the thin southern core.
- **Proximal.** The 128 cm line misses D17 and SAN15-12. The latter has a 150 cm minimum against about 84 cm predicted. The nearest site is 1.91 km from the inferred peak. Interpret the quarry cluster with the observation details and the registration errors above.

Before applying the segmented tail, the direct Earth integrals of the lower quartile, median and upper quartile fields are 37.8, 125.0 and 595 km³. These describe pointwise maps. There is no joint volume interval. Of that native median integral, 98.8% lies outside the station hull and 95.3% beyond the most distant observation. The [alternative laws and screens](../../../eruptions/upper-scoriae-1/results/steered-phase-shapes/volume-methods/volume-methods.csv) also show unstable extrapolation. Fitted exponential segments give 15.2 km³, while power and Weibull tails each yield about 1,859 km³ on the primary screen. Even the preferred estimate depends heavily on a few offshore beds.

### Withheld observations

Holdouts score the native SPS fit before continuation. The nine splits were fixed before fitting and replayed with the same observation types. Scores average populated folds equally. Coverage is for the five measured beds in each design.

| Design | Measured log loss | 50% coverage | 95% coverage | Floors | Exceedance loss | Ceiling loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic | 2.393 | 12.5% | 100% | 36 | 0.834 | 2.288 |
| Quadrants | 1.901 | 22.2% | 100% | 36 | 1.163 | 3.310 |
| Outer band | 3.851 | 0% | 100% | 5 | 1.244 | 0.376 |

With only 31 land minima in training, the outer-band median for P08-2 is 0.0013 cm against 13 cm measured. Even that observation fits under the 97.5th percentile of 24.49 cm. Wide intervals explain the high coverage. Mean absolute log error in this band is 8.144.

### Sensitivity to field choices

I reran all 80 fits including the reference with the current anchored segmented rule. Each uses the standard predictor, 193 radial samples and 720 bearings. Recreate each alternative by changing just the stated records in the reported table and rebuilding the minimum-fit input. These stress tests leave the published evidence and splits fixed. Measure reach change as the largest absolute displacement of the 8 cm crossing on any common bearing after continuation. Use the mapped thickness at the omitted location for the last column. This differs from the native holdout statistic above.

| Omitted core | Bulk km³ | Largest reach change (km) | Mapped prediction (cm) |
| --- | ---: | ---: | ---: |
| P08-2 | 1.987 | 173.4 | 0.005 |
| P30-2 | 24.710 | 54.0 | 15.908 |
| P37-1 | 7.387 | 41.8 | 2.432 |
| P39-2 | 6.213 | 58.4 | 1.399 |
| P40-1 | 7.839 | 45.6 | 2.405 |
| P46-1 | 4.631 | 77.8 | 0.490 |
| KL49 | 30.242 | 109.8 | 28.619 |
| U1593A | 7.156 | 40.2 | 12.665 |

- Removing land sites one at a time gives 12.591–13.413 km³ with up to 19.37 km movement. Dropping KAT and SAN15-12 together gives 13.880. Dropping those plus D03–05 gives 14.644. Omitting D14–21, D22–32 or just D24–27 gives 13.386, 9.904 and 12.901 respectively.
- Using first picks gives 12.812 and undoing the D24–27 translation gives 12.814. Swapping adjacent pairs D06/07, D18/19, D24/25 or D25/26 gives 12.785–12.811. Replacing KAT with D02 gives 12.871. Raising the photo floor to 110 cm gives 12.796. Adding a hypothetical 25% or 50% to all 33 land floors lacking U gives 13.953 or 14.995.
- Moving the 32 rim marks by 180 m on each axis NE or SW gives 11.834 or 13.916. Doubling the NE shift gives 10.962. Shifting the vent alone 0.007° east or west gives 16.427 or 10.226.
- Treating P30 as measured at 13, 32 or 35 cm gives 22.997, 27.037 or 27.442. Changing P39, P40 and P46 to 11, 18 and 12 cm gives 12.295, 12.087 and 18.805 separately and 16.955 together. Taking the U1593A gross 125 or 136 cm as a measurement gives 13.256 or 13.327. Using 5 cm as an exact KL49 measurement gives 18.472 and moving the original ceiling to the register fix gives 12.798.
- Excluding the five eastern POS records gives 0.956. Excluding just the five exact measurements gives 0.466. Omitting all POS records gives 0.597. Omitting all marine sites gives 0.323. Dropping P08-2 with D33 gives 2.236. Dropping P30, P39, P40, P46, KL49 and U1593A gives 0.956. Offshore control dominates the estimate.

## Credits

Positions, identifiers and depths adapted from Kutterolf, Freundt, Druitt, McPhie, Nomikou, Pank, Schindlbeck-Belo, Hansteen and Allen (2021), [Thicknesses and occurrence of tephras in the Aegean and Mediterranean cores from POSEIDON cruise POS513](https://doi.org/10.1594/PANGAEA.937486), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We added station joins, short IDs, interpretations and bounds. The island drawing uses GSHHG 2.3.7 by P. Wessel and W. H. F. Smith. Controls and checks contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA.
