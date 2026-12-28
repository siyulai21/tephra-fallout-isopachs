# Santorini's Middle Pumice eruption

The [Anafi Basin audit](anafi.md) adds a 4 cm bed at U1592A, bringing the survey to **35 sections**. See the [updated estimates and holdouts](../../../eruptions/middle-pumice/README.md). The figures below describe the earlier survey.

## Earlier survey

The W-2 ash at KL51 dates the eruption to **141.0 ± 2.6 ka**, by interpolation in a marine age model. This fills part of the sparsely sampled interval between Cape Thera and Vourvoulos in the catalogue. Both the age and the reconstruction depend on correlations between different facies.

[Reported constraints](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/middle-pumice-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/middle-pumice-fitting.csv) · [Phase readings](../../inputs/middle-pumice-phases.csv) · [Checksums](provenance.json) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#middle-pumice) · [Reconstruction](../../../eruptions/middle-pumice/README.md)

![Locations, field IDs and thicknesses on Santorini with a separate enlargement of the Phira sites](rim.png)

## Fall sequence and preservation

[Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), §2.b.2, Figs. 10d and 11 and the field guide on p. 126, describe an inversely graded Plinian fall **MP-A** (Thera Tuff), locally welded near Phira, and a final thinner andesitic fall **MP-C**. They infer a common Kameni Line source. Retain measured thicknesses in place, without decompaction or unwelding. The intervening **MP-B** lag breccias, ignimbrites and spatter agglomerates record density currents. Omit them, including the 60 m ponded section. Impact sags and flow erosion cut the A surface. Exclude reworking and the neighbouring M7 and M8 eruptions.

| Sections | Phase records | Interpretation |
|---|---:|---|
| D01–26, D28 | 27 | Survey of MP-A only. Each recorded bed has a numerical reading, but C was outside the survey and scouring can reduce local thickness. All partial. |
| D27, Aspronisi | 2 | Local basal fall MP-A0 and the overlying MP-A portion. Both at one section, C unmeasured. Partial. |
| SAN15-03 and SAN15-09 | 2 | Distinct Phira faces. The former logs A and the latter C. Both partial. |
| P37-1, P40-1, KL51 and U1593B | 4 | Four buried, discrete deposits. Infer complete local sequences, with two thickness ranges and two point measurements. The contributing phases remain unresolved. |

The 35 readings yield 34 totals. The 30 land totals are **minima**. The fitting CSV uses those floors as points and the holdouts score them as exceedance events. The completeness of a phase reading refers to the measured bed as preserved. None of the land sections documents both A and C. No uniform C correction enters the catalogue. Offshore, a single local layer could include primary airborne ash from more than one stage. Keep `undifferentiated_distal` and ambiguous phase attribution even where chemistry favours A. There is no verified `cumulative_all` row.

## Reading the MP-A survey

[Marks and decisions](marks.csv) · [Shore controls and checks](controls.csv) · [All numbered island positions](rim.png)

Use the **middle left** panel of Druitt Fig. 11 on p. 109. The caption credits most measurements to [Sparks & Wright (1979)](https://doi.org/10.1130/SPE180-p155) and identifies the two starred additions. Treat the reprinted survey as one lineage. Neither the generalized stratigraphy nor the adjacent panels supply MP-C thickness points. Only upright numbers attached to marks or leaders enter the transcript. Exclude inclined isopach values, inferred fields and regional ranges.

- Follow the east rim from 1,070, 875 and 600 cm at D01–03 past the two close pairs D05–06 (350, 360) and D07–08 (270, 250). The upper line of the latter pair runs horizontally. The lower dot has a bent leader. D09 lies above and right of D10. The 258 at D10 is distinct from the 260 at D09.
- Read D16–21 at the ends of the six southern leaders, east to west, giving 365, 420, 500, 360, 300 and 240 cm. D22–26 are individual dots around Akrotiri, including 220 and 275 cm on the southern shore.
- The **144 cm** plotted at D27 excludes the basal **144 cm** fall found only on Aspronisi. The caption explicitly gives 288 cm for the full MP-A. Use MP-A0 as a local identifier for the basal bed and MP-A for the plotted component. Sum them once and check against the caption. The other starred point, D28 on Therasia, reads 18 cm.
- The same reader made a second pass on enlarged pixels on 27 December 2026 UTC. Both passes agree on the 28 numeric labels. Small centre shifts, merged dots and leader assignments remain possible. Both sets of picks are in the ledger. No independent transcript or station list accompanied the accessible paper.

### Coordinates

On the unrotated 2,424 × 3,469 scan from PDF page 15, take a 680 × 790 pixel window starting at (220, 1000). Use x right, y down, upper-left pixel centre (0.5, 0.5). Fit independent affine regressions of longitude and latitude against x, y and a constant. Repick the [shoreline landmarks](../vourvoulos/README.md#registration-and-limits) on this panel against [Copernicus GLO-30 N36 E025](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_E025_00_DEM/Copernicus_DSM_COG_10_N36_00_E025_00_DEM.tif), with longitude 25 + column/3600 and latitude 37 − row/3600. The panel lacks a graticule. At 89,580 and 110,970 m per degree the radial RMS is 128 m across 10 ties and 235 m across nine withheld checks before local correction. The largest check error is 488 m at Akrotiri. A dot spans about 210 m. Decimal places support replay only.

At D27 the initial affine pick lands on a water pixel. The entire islet is displaced. Preserve the local offset of the dot from the islet centre (185.5, 482.5) and translate that centre to DEM post (1252, 2220), a 195 m correction used only here. The accepted post is 69 m high, though the generalized GSHHG edge puts it 65 m offshore. Keep both solutions in the ledger. All 28 final positions have positive relief (29–186 m). Modern shores register the stations, and do not establish the ancient coast.

The centre (421, 349) of the stippled vent disk maps to about 25.4198° E, 36.4142° N. Use **25.420° E, 36.414° N** as a proxy. The authors inferred the position from the distribution. No independent vent survey or thickness measurement at the vent is implied.

### Separate quarry logs

[Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), Table S1-1 and Figs. S1-1f and S1-12, identify a grey-pink basal fall and a light brown bed lying below M8. The GPS fixes place SAN15-03 (2 m = 200 cm A) **275 m** NNW of SAN15-09 (70 cm C), consistent with the two locations on the station map. They cannot form one 270 cm total. The two faces are about 42 and 233 m from D04 respectively. D04 reports 450 cm A. The map uncertainty admits possible overlap, especially with SAN15-03, but the different surveys, thicknesses, exposures and irregular A contact do not identify a shared section. Retain separate measurements. D04 and both logs stay on the same side of every split. Test dropping the close pair and the wider cluster.

### Replay on an authorized copy

The paper and source pixels remain outside Git. The following local check requires Poppler, Pillow and NumPy. Set `PAPER` to the cited 1989 PDF, run from the repository root and open `results/middle-pumice-plate/marked.png` beside the unmarked `plate-000.png`. The 28 ID cards pair original and circled pixels at twice native size. The enclosing figure includes the legend and caption. The public station diagram is an independent redraw.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/middle-pumice")
out = Path("results/middle-pumice-plate")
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
    if r["Mark"] == "D27":
        ll += [25+1252/3600, 37-2220/3600] - np.array([185.5,482.5,1]) @ matrix
    assert np.max(abs(ll - [float(r["Lon"]), float(r["Lat"])])) < 5.1e-8
    x += 220
    y += 1000
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    tx, ty = 780, 1240 + i*27
    if 13 <= i <= 20:
        tx, ty = 725, 1610 + (i-13)*23
    if i >= 21:
        tx, ty = 330, [1514,1542,1570,1609,1644,1472,1265][i-21]
    a,b = int(x)-105, int(y)-65
    crop = im.crop((a,b,a+245,b+287))
    label = r["Mark"]+"  MP-A  "+r["Read_cm"]+" cm    "+str((x-220,y-1000))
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

## Marine sections

### POSEIDON POS513

[Station decisions](stations.csv) reconcile 57 gravity and three box deployments in the [cruise register](https://www.pangaea.de/expeditions/events/POS513?format=textfile) with all 159 [Table 3 entries](../../sources/minoan/pangaea_937486.tsv). Leave out multibeam tracks. Eleven casts have no table rows, 46 have other units only and three intersect CA16. Blank cells and unreported horizons have no thickness implication.

[Kutterolf et al. Part 1](https://doi.org/10.1029/2021GC010010), Table 1, Figs. 3g, 7 and 9 and the CA16 discussion on pp. 18–21, connect the three glass populations to the upper part of the MP fall. The chemistry alone does not identify every phase that landed there. Reconcile capitalization and the duplicated word in the age data by sample ID and depth.

| Core and sample | Local evidence | Decision |
|---|---|---|
| 28-1, 146–155 cm | Dispersed ash, although Table 3 lists 9.0 cm. Chemical subsamples include 146–147 cm. | Preserve the 9 cm host span in the ledger. Neither the subsample width nor the whole span gives a discrete bed. Without concentration, area and retention data, dilution and loss leave both original endpoints open. |
| 37-1, 296–310 cm | The text refers to Fig. 3f, but the photograph labelled MP is **3g**. The photo gives 296–309 cm, Table 1 and the archive give 296–310. The ash grades upward and has a bioturbated top. | Two plausible picks give **13–14 cm**. Both delimit one distinct layer. The gradation and enclosing sediment favour a preserved local bed, with an uncertain mixed margin. Test a 13 cm floor for possible loss. Two glass averages refer to the same bed. |
| 40-1, 445–446 cm | Part 1 explicitly describes a distinct deposit. It lies between CA15 and the deeper CA17. | **1 cm**, a buried layer recovered within the core. No core-catcher qualifier at this horizon. |

The [ages](https://doi.org/10.1594/PANGAEA.937494), [average chemistry](https://doi.org/10.1594/PANGAEA.937662) and [individual analyses](https://doi.org/10.1594/PANGAEA.937655) check identities. Use station coordinates from Table 3. They differ from the deployments by 5.8, 9.6 and 5.0 m respectively. In Part 1 Fig. 1b the 25° and 27° E ticks lie at x = 197.2825 and 428.35959 PDF points, 37° and 36° N at y = 398.52371 and 513.20068 from the top left. The nearest green symbols are 0.36, 0.46 and 3.45 km away by linear interpolation. Station 40 lies at the map edge. Its position is supported by the station label and independent cast record. A nearest symbol alone cannot identify a recovery.

Positions, identifiers and measurements adapted from Kutterolf, Freundt, Druitt, McPhie, Nomikou, Pank, Schindlbeck-Belo, Hansteen and Allen (2021), [Thicknesses and occurrence of tephras in the Aegean and Mediterranean cores from POSEIDON cruise POS513](https://doi.org/10.1594/PANGAEA.937486), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We added the joins, short IDs, interpretations and bounds. The island drawing uses GSHHG 2.3.7 by P. Wessel and W. H. F. Smith. Controls and checks contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA.

### Meteor KL51 and IODP 398 U1593B

**KL51.** Wulf §§4.2.1 and 6.6, Figs. 1 and 8a and Table 2 describe **2.5 cm** of relatively coarse lapilli from 452.5 to 455 cm below the seafloor, between sapropels S6 and S5. The discrete, internally recovered W-2 bed has a close MP-A glass match. The neighbouring M7 ashes at 466 and 482 cm and the younger horizon above W-2 are separate. The [M40/4 register](https://www.pangaea.de/expeditions/events/M40/4?format=textfile) locates KL51 at 34.80830° N, 27.28770° E, water depth 2,157 m. Wulf's 34°48′49.8″ N, 27°17′46.2″ E plot 988 m away at MC525. Use the named piston core and test the alternative. KL49 ends too recently.

**U1593B.** The [IODP site chapter](https://doi.org/10.14379/iodp.proc.398.107.2024), §2.2 and Table T1, place hole B at 36°34.4916′ N, 25°24.9000′ E. The projected position (UTM 35N, 358.19 km E and 4048.88 km N) agrees with Fig. F1 northwest of Kolumbo. Check both halves of B, independent of A and C.

- [Metcalfe et al., supplementary data](https://doi.org/10.1130/GEOL.S.31093381.v5), Table S6, assign 6H-1W, 11–35 cm to MP by composition and stratigraphic position. Table S9 row 28 gives 0.24 m at 44.31 m. Table S4 glass at 30–32 cm lies inside the bed. The authors screen for drilling disturbance, fresh glass and sharp conformable bases.
- Table S1, U1593B rows 57–59, records ash in 6H-1A from 15 to 36 cm (44.35–44.56 m), between calcareous tuffaceous mud and ooze with ash pods. Bracket the bed by the two coherent descriptions, **21–24 cm**. Mixing top and base across halves would manufacture different contact pairs. Pods, analytical samples and the separate deeper Cape Thera bed do not contribute. No second registered MP interval was found in the other U1593 or U1590 sheets.

## Search and remaining leads

On 27 December 2026 UTC we checked the paper library, Crossref, OpenAlex, DataCite, PANGAEA, ship logs and IODP records. Some OpenAlex keyword searches were rate limited. Crossref and DOI lookups, cited papers and their supporting tables supplied the usable records. Followed Santorini, Santorin, Thera, Thira, Phira/Fira, Thera Tuff, MP-A, MP-C, Middle Tuff Sequence, W-2, CA16, MIS 6, 141 and 145 ka and individual station codes.

| Route | What could be traced |
|---|---|
| Caldera walls, quarries and islands | `μέση κίσσηρη Σαντορίνη τέφρα εκρήξεις Φηρά`, `mittlerer Bimsstein Thera`, `Thera Pyroclastic Formation Druitt thesis 1983`. No additional station list located. Seek the original MP-C field map and [Boyce & Gertisser's welding sections](https://doi.org/10.1016/j.jvolgeores.2012.01.004) to check overlaps. Full station logs from these and Sparks & Wright were unavailable. |
| Lakes, bogs and boreholes | `Σαντορίνη Τέφρα Μέση Κίσσηρη Πυρήνας Αιγαίου λίμνη τύρφη`, `Santorini orta pomza göl çökel tefra Ege Denizi`, `Middle Pumice 141 ka Sulmona Prespa Acigöl Tenaghi Philippon`. No independent correlated bed with usable contacts beyond the marine records. |
| Eastern Mediterranean cruises | `Santorin ponces moyennes téphras carottes marines`, `tefra pomici medie Santorini carotaggi marini Mediterraneo orientale strato W-2`, `TR172-19 TR172-27 Federman Vinci`. Inspected the assignments below and compared the distal distributions in Wulf Fig. 10 and Kutterolf Part 2 Fig. 6a. |

**TR172-19 and -27.** Part 1 cites [Federman & Carey (1980)](https://doi.org/10.1016/0033-5894(80)90026-5). [Trident 172 Table 1](https://web.uri.edu/wp-content/uploads/sites/916/TR172.pdf) and the [ship crosswalk](../Minoan/occurrence-review/localities.csv) identify the cores near 34.708° N, 30.15° E and 35.92° N, 26.05° E. Retain both as leads. The accessible text supplies no W-2 thickness or paired contacts. Minoan thicknesses belong to a different eruption. The deeper 305–307 cm layer at TR172-27 is assigned to Cape Thera.

**KB28.** Part 1 attributes [Vinci's](https://doi.org/10.1016/0025-3227(85)90165-3) 327–330 cm interval to MP. [Zhang et al. (2023)](https://doi.org/10.1016/j.quascirev.2023.108054), Figs. 1–2 and discussion, show a competing Vourvoulos assignment. The mean glass data fail to separate them and the sapropel numbering is disputed. Keep this 3 cm candidate outside both primary fits until the original contacts and stratigraphic tie can be verified. Test its possible leverage using a rough location by KL51 from Fig. 1. The schematic in Fig. 2 cannot establish thickness.

**LC21.** [Satow et al. (2015)](https://doi.org/10.1016/j.quascirev.2015.04.005) suggested MP for the 42 cm layer ending at 11.190 m. The newer Wulf §6.4 correlation and Kutterolf Part 1 place it with [Cape Thera](../cape-thera/README.md#other-cores). Leave it there. No contours, sample lengths, inferred bulk volumes or blank stations supply points here.

## Sensitivity to field decisions

Before fitting we froze the source rows, alternatives, signs of the bounds and the [nine partitions](../../../eruptions/middle-pumice/results/steered-phase-shapes/partitions.json). We checked all IDs, train–test separation, event counts and split digests after the fit. We used the registered Steered Phase Shapes model throughout. The 68 full fits below include the principal fit and 67 changes of evidence or location made one at a time. The review compares bulk volume, direct Earth integral and outer crossings on the same 720 × 193 polar sampling scheme. No holdout result determines the accepted observations.

| Condition | Terminal km³ | Direct km³ | Longest 8 cm radius, km | Largest 8 cm shift along any ray, km |
|---|---:|---:|---:|---:|
| Accepted | 2.611 | 28.974 | 111.1 | — |
| Omit P37-1 | 1.345 | 28.417 | 115.7 | 23.4 |
| Omit P40-1 | 5.597 | 22.014 | 128.7 | 58.9 |
| Omit KL51 | 1.600 | 14.095 | 96.3 | 16.2 |
| Omit U1593B | 2.983 | 14.437 | 86.2 | 46.7 |
| Omit both POS513 beds | 1.025 | 31.135 | 187.1 | 76.1 |
| Omit P37-1 and KL51 | 0.831 | 9.720 | 82.2 | 38.4 |
| Omit both exact beds | 1.174 | 19.052 | 226.5 | 116.8 |
| Omit both ranges | 1.843 | 9.030 | 66.5 | 49.7 |
| Omit all marine beds | 0.847 | 1.333 | 52.6 | 59.8 |
| Omit D01 / D02 separately | 3.279 / 3.333 | 21.800 / 21.270 | 86.5 / 86.5 | 34.6 / 35.5 |
| Omit D04 and SAN15-03 | 2.779 | 29.722 | 114.1 | 5.0 |
| Omit both quarry logs | 2.768 | 28.134 | 113.9 | 5.6 |
| Omit both logs and D03–06 | 2.997 | 28.608 | 115.5 | 12.0 |
| Omit D16–21 | 2.393 | 24.351 | 93.7 | 17.6 |
| Omit D22–26 | 2.885 | 16.837 | 77.6 | 61.0 |
| Omit D27 / D28 separately | 2.547 / 3.796 | 30.144 / 20.410 | 117.6 / 83.9 | 6.8 / 43.0 |
| Omit D27 and D28 | 3.617 | 19.449 | 82.1 | 49.2 |
| D27 plotted part only | 2.601 | 30.714 | 120.0 | 9.0 |
| P37-1 at 13 / 14 cm | 2.736 / 2.797 | 31.886 / 32.209 | 121.2 / 121.8 | 10.1 / 10.7 |
| U1593B at 21 / 24 cm | 3.098 / 3.138 | 22.073 / 23.028 | 81.6 / 81.6 | 45.2 / 44.8 |
| Conditional 9 cm ceiling at POS513-28 | 2.622 | 28.654 | 111.2 | 6.2 |
| Tentative KB28 at 3 cm | 3.609 | 23.578 | 86.0 | 46.5 |

Only the land-only scenario uses the sparse-brackets screen. All others use quarter-perimeter support. When omitted singly, the model predicts 2.46, 11.33, 0.68 and 3.21 cm at P37-1, P40-1, KL51 and U1593B respectively. Fitting a minimum at either interval's lower endpoint gives the corresponding point fit. A ceiling on the original thickness at POS513-28 would require local retention without compaction or export. KB28 uses an approximate 27.12° E, 34.70° N for a stress test only.

Deleting one land site at a time gives 2.526–3.796 km³. Removing D28 changes a 2 cm crossing by up to 197 km. Without D04, SAN15-03 or SAN15-09 in turn, volumes are 2.655, 2.719 and 2.641 km³. The first picks including raw Aspronisi give 2.608 km³. Raw Aspronisi alone gives 2.606. Separate adjacent swaps at D05–06, D07–08 and D09–10 shift the 8 cm crossing by at most 0.27 km. All three retain volumes between 2.604 and 2.614 km³.

Shifting all mapped marks 170 m each east and north gives 2.540 km³. The opposite shift gives 2.744 and a doubled NE shift 2.465 km³, changing 8 cm reach by up to 15.5 km. Wulf's KL51 fix changes that reach by less than 0.05 km. Moving only the vent 0.007° east or west yields 3.693 or 2.443 km³. Adding a hypothetical 35 or 70 cm of C at all A sections gives 3.718 or 4.067 km³. These deliberately uniform scenarios illustrate missing-phase sensitivity. One MP-C exposure cannot establish the actual distribution.

## Map and predictive limits

[Three views](../../../eruptions/middle-pumice/results/steered-phase-shapes/deposit.png) · [Geometry](../../../eruptions/middle-pumice/results/steered-phase-shapes/support.json) · [Volume profiles](../../../eruptions/middle-pumice/results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Fold scores](../../../eruptions/middle-pumice/results/steered-phase-shapes/folds.csv)

- The 8 cm line encloses 31 of 34 sites and about 11,715 km². Its longest radius runs 111 km toward 203°, unsupported by a marine station in that direction. The three eastern and southeastern cores lie outside the main panel. See observation details [01](https://github.com/siyulai21/tephra-fallout-isopachs/blob/feb679c01f8dedbc7be347d51ac2319bb17a89d6/eruptions/middle-pumice/observations/detail-01.png) and [06](https://github.com/siyulai21/tephra-fallout-isopachs/blob/feb679c01f8dedbc7be347d51ac2319bb17a89d6/eruptions/middle-pumice/observations/detail-06.png). P37-1 at 75.8 km east reads 13–14 cm against 5.13 cm modeled. P40-1 at 102.5 km and KL51 at 245.7 km show the opposite ordering to the model. Their bearings differ by about 9°.
- The intermediate view includes 31 sites. Northern U1593B lies beyond 16 cm despite a 21–24 cm bed. The proximal view resolves ten sites but the Phira symbols overlap. See the inset above. The 256 cm contour misses D09, D11, D12, D16, D24 and D27 among 20 qualifying minima. The 512 cm level encloses no station despite the three largest readings. The predicted 1,575 cm vent peak lacks a direct observation.
- All six displayed levels close without flagged sharp turns. Smoothness gives little assurance about the southwest extension. The gap clockwise from 288.8° spans 69.7° and accounts for 2.1% of the direct integral. **96.5%** of that integral falls outside the station hull and **79.8%** beyond the farthest site.

The primary **2.611 km³** comprises 1.465 km³ inside the 16 cm contour and 1.145 km³ in the terminal exponential tail (43.9%, independently rounded). The screen accepts 19 ranks, using the outer nine for the slope. Only 28.8% of the terminal perimeter lies within the station hull. A one-doubling slope gives 2.971 km³. [Kutterolf et al. Part 2](https://doi.org/10.1029/2021GC010011) estimate 9.2 km³ of fall from a wider interpreted field including legacy cores. Their Fig. 6a shows a more southeasterly reach. The disagreement is large. Neither the SSW extent nor the tail is well fixed by these stations.

The median surface integrates to **28.974 km³** over Earth. Integrals of its pointwise quartiles are 9.660 and 117.337 km³. They describe marginal uncertainty only. No joint volume interval is available. Continuing the same core with exponential segments, power law and Weibull gives 3.021, 149.997 and 149.997 km³ on both quarter-perimeter and site-brackets-only screens. The survey-majority screen retains just eight ranks and gives 0.740, 166.464 and 1.037 km³. The power law diverges on an infinite plane. The extreme differences reflect weakly constrained tails.

| Holdout | Measured log loss | Mean absolute log error | Minimum loss (count) | Interval loss (count) |
|---|---:|---:|---:|---:|
| Geographic blocks | 2.062 | 1.174 | 0.893 (30) | 4.453 (2) |
| Quadrants | 2.291 | 1.727 | 1.155 (30) | 4.430 (2) |
| Distal | 2.643 | 3.225 | 0.900 (5) | 5.250 (2) |

Each design covers one of two measured beds at 50% and both at 95%. These scores have very little power to assess calibration. Withholding the outer band leaves only land minima to train the model. KL51 then has a predicted median of 0.020 cm versus 2.5 cm observed, with a 95% upper prediction of 226 cm. The geographic holdout assigns D18's 500 cm floor about 14% exceedance probability, and the quadrant holdout assigns D27's 288 cm floor about 5%. Treat this reconstruction as sensitive to preservation, offshore sampling and the chosen continuation.
