# Upper Scoriae 2 fallout on Santorini and in the Aegean

The [Anafi Basin audit](anafi.md) adds a 20 cm bed at U1592A, bringing the survey to **27 sections**. See the [updated estimates and holdouts](../../../eruptions/upper-scoriae-2/README.md). The figures below describe the earlier survey.

## Earlier survey

[Expedition 398](iodp398.md) adds two Anhydros Basin minima to the 24 observations below.

[Reconstruction](../../../eruptions/upper-scoriae-2/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#upper-scoriae-2) · [Reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/upper-scoriae-2-reported.csv) · [Fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/upper-scoriae-2-fitting.csv) · [Phase table](../../inputs/upper-scoriae-2-phases.csv) · [Source hashes](provenance.json)

This eruption fills a gap between Shikotsu 1 and the Youngest Toba Tuff in the age distribution of the first 57 cases. Use **54 ± 3 ka** (1σ). [Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), discussion of the Upper Scoriae 2 age, prefer the whole-rock ⁴⁰Ar/³⁹Ar plateau on fall material to the older K–Ar result. It lies between the underlying Skaros shield (67 ± 9 ka) and lava above a palaeosol on Therasia (48.2 ± 2.4 ka). The old radiocarbon age near the method limit and the modelled time of the marine X-1 doublet are poor substitutes for the direct date.

## What fell

[Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), §2.b.6, Figs. 6–7, 11 and 14, pp. 114–115 and field guide p. 126, distinguish this eruption (US2, USC2, Quarry Member) from **Upper Scoriae 1** beneath the intervening Skaros lavas and soils. The older name “Upper Scoriae Bank” can refer to either. The target includes all primary airfall from the early dacitic and later more mafic activity.

| Stratigraphic evidence | Treatment |
|---|---|
| Cream or oxidised orange pumice US2-A | The only separately measurable subaerial fall identified in the logged sequence. Retain one bed per physical section. |
| US2-B, well sorted scoria at some exposures | Scours A, fills channels and fines outwards. Follow Druitt's flow interpretation and the later surge assignment in Wulf Supplement S1. Exclude B at the cliffs. |
| US2-C and D | Exclude hot surge, flow, lithic lag, welded spatter and ignimbrite. The 50 m near Oia describes the agglomerate. Neither its thickness nor the 16 m channel fills measure fallout. |
| Offshore CA10 and possible upper X-1 | Preserve the entire correlated ash bed, including andesitic ash where present. Airborne fines from the later activity can reach the seafloor independently of the onshore currents. The cores do not resolve pulse thicknesses. Keep these as `undifferentiated_distal`, with uncertain phase attribution. |
| Older US1, M10 and younger M11 activity | Exclude their beds, including Cape Tripiti and the lower X-1. No summation across nearby sections, successive cores or chemistry samples. |

There are **24 independent input locations**, 11 sections inferred complete and 13 partial. The 11 measurements, 12 minima and one range have distinct meanings. The fitting policy retains minima as points at the preserved value. Each withheld minimum contributes an exceedance score. The 3.5 cm measurement in a possibly condensed sequence remains a measured bed in a partial section.

## Caldera wall

[Sixteen candidate marks](marks.csv) · [Registration controls](controls.csv) · [Inspect the original with a licensed copy](#inspect-the-source-plate)

![Redrawn station map distinguishing measured and minimum thicknesses and the Skaros alternative](rim.png)

Read the black dots on the **bottom left panel** of Druitt Fig. 11, printed p. 109. The caption gives centimetres. The curved lines, breaks, unmarked contour labels, stippled vent disk and neighbouring LP, MP, US1, CR and Minoan panels supply no thickness. Two visual passes on 26 December 2026 UTC, first across the complete panel and then at native pixel enlargements, agree on all 16 numerals. This was a self-check. The second centres use the dark interior of each dot. The largest repeated offset is about two pixels.

- **D01–04**. On northern Thera infer whole local falls from the survey of bed thickness under the northern spatter facies. Druitt locates the erosive B unit farther south. The map gives no individual contact descriptions.
- **D05 and SAN15-27**. The 84 cm symbol falls 109 m from the 50 cm section at Cape Skaros. This is within registration error. The two studies give no separate log ties sufficient to resolve two exposures. Prefer the located section in [Wulf S1](https://doi.org/10.1016/j.earscirev.2019.102964), Table S1-1 and Figs. S1-1c and S1-20. Convert 36°25′56.75″ N, 25°25′06.52″ E to 36.43243056, 25.41847778. The knoll on Skaros lavas and the photographed A–B contact agree with this map position. Infer a whole local bed from the listed basal thickness below the cap, without claiming an exposed lower contact in the close-up. Test D05 as a replacement. Neither the difference nor the sum is a fall unit.
- **D06–13**. The readings down the Phira reach to southern Thera are preserved minima. Druitt describes discontinuous A at the quarries and B cutting into A in the southern sector. Apply this erosion risk across the reach as a conservative inference. Individual depths of erosion are unknown. At D08–10 the upper, middle and lower dots read 38, 41 and 30 cm respectively. The 41 sits left of the middle dot. D11 has its own 30 cm label. D12 and D13 are separate 27 and 20 cm dots.
- **D14–16**. Carry the same partial judgment into southern Therasia and Aspronisi where B is also reported. The 15 and 31 on Therasia sit by separate dots close to crossing lines. At Aspronisi use the 16 beside the island, excluding the 15 printed along the broken curve to the southeast.

### Position checks

The original panel has a scale bar and no graticule or specified datum. Work in the unrotated 2,424 × 3,469 one-bit image on PDF page 15. Map coordinates are pixels relative to the crop starting at (244, 1770), x right, y down, first pixel centre (0.5, 0.5). Retain 710 × 700 pixels including the southern tip. The [control table](controls.csv) pairs capes and bends with the indicated global grid posts in [Copernicus GLO-30 N36 E025](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_E025_00_DEM/Copernicus_DSM_COG_10_N36_00_E025_00_DEM.tif). Use longitude 25 + col/3600 and latitude 37 − row/3600. Zero elevation separates sea from positive heights for this check.

Fit an affine map by unweighted least squares on ten controls. In WGS84 degrees, multiply the row vector `[x, y, 1]` by the following matrix.

```text
 0.000284382945  -0.000005897068
-0.000005340208  -0.000229641726
25.3089212       36.4946588
```

For D01 the repeat centre (357.5, 137) gives 25.4098565° E, 36.4610896° N using unrounded coefficients. The stippled disk centre (335, 328) gives the approximate Kameni Line source at **25.4024° E, 36.4174° N**. This is the field authors' inferred vent. It depends on their survey. Test the [GVP reference location](https://volcano.si.edu/volcano.cfm?vn=212040) separately.

One pixel spans about 25.5 m. A dot spans about 0.2 km. At 89.58 and 110.97 km per degree the fitted control RMS is 148 m (largest 375 m in southern Therasia). Nine unused landmarks give 206 m RMS, worst 388 m at the Akrotiri bend. All station marks lie within the control hull. Aspronisi is near its western edge. Seven decimals permit numerical replay only. The [full GSHHG shoreline](../../../src/empirical_isopach/assets/shorelines/README.md) places every retained cliff point on land and every core offshore. Aspronisi is particularly sensitive to registration, with 56 m to shore. These checks use the modern islands. They do not reconstruct the coastline at 54 ka.

The independent station drawing uses GSHHG 2.3.7 (P. Wessel and W. H. F. Smith). Control locations contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. No third-party scan or DEM raster is distributed here.

### Inspect the source plate

The [original](https://doi.org/10.1017/S0016756800006270) and the paper's pixels remain with the rights holder. For a copy of the same scan, run the following at repository root with Poppler, NumPy and Pillow. Set `PAPER` to the path of *Explosive volcanism on Santorini, Greece.pdf*. The full unmarked and annotated page and the 16 native-pixel close-ups stay in the ignored `results` directory. Match each card to its row in [marks.csv](marks.csv) for both readings, position and decision. In the source file the zero-based embedded image object on that page is the first image (PDF object 63). Neither resampling nor page rotation enters the picks.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/upper-scoriae-2")
out = Path("results/us2-plate")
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
    assert np.max(abs(ll - [float(r["Lon"]), float(r["Lat"])])) < 5.1e-8
    x += 244
    y += 1770
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    a, b = int(x) - 50, int(y) - 42
    im.crop((a, b, a+100, b+84)).save(out / (r["Mark"] + ".png"))
    tx = 259 if i >= 13 else 805
    ty = 1770 + [119, 153, 187, 221, 266, 315, 345, 375, 405, 435, 465, 495, 525, 308, 388, 458][i]
    draw.ellipse((x-7, y-7, x+7, y+7), outline="red", width=2)
    draw.line((x + (8 if tx>x else -8), y, tx, ty), fill="#1577bb")
    draw.text((tx, ty), r["Mark"], fill="#123457", anchor="rm" if tx<x else "lm",
              stroke_width=2, stroke_fill="white")
overlay.save(out / "marked.png")
```

## Marine beds

The [POS513 ledger](stations.csv) crosswalks 159 rows in [Kutterolf et al., Table 3](https://doi.org/10.1594/PANGAEA.937486) ([archived table](../../sources/minoan/pangaea_937486.tsv)) to 57 gravity and three box deployments in the [cruise register](https://www.pangaea.de/expeditions/events/POS513?format=textfile). Exclude 12 multibeam operations. Eleven casts lack thickness rows. Another 42 have data for other events only. Neither class implies a nondetection.

The seven core rows adapt the positions and thicknesses from Kutterolf, Freundt, Druitt, McPhie, Nomikou, Pank, Schindlbeck-Belo, Hansteen and Allen (2021), [Thicknesses and occurrence of tephras in the Aegean and Mediterranean cores from POSEIDON cruise POS513](https://doi.org/10.1594/PANGAEA.937486), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The short identifiers, interval reconciliation and preservation judgments are additions here.

[Kutterolf et al., Part 1](https://doi.org/10.1029/2021GC010010), §§5.2 and 6.3.2, Table 1 and Figs. 7, 9, 12–13 correlate CA10 using glass chemistry, olivine and stratigraphy. Their primary classification admits more than one final transport mechanism. Infer settling through water for the discrete ash bands given their regional continuity, positions within host sediment and lack of identified flow facies in these specific beds. The darker glass and fine ash extend coverage beyond the cliff pumice. Lateral focusing remains possible. No mapped current, ash pod or sample-only window contributes a thickness.

| POS513 cast | cm below seafloor | Adopted cm | Log evidence |
|---|---:|---:|---|
| 9-1 | 314–326 | 12–13 | West of Thera. Fig. 12 places sediment below the bed before recovery ends at 333 cm. Table 3 explicitly gives 13 cm. Depths and the sample label span 12 cm. Bound the same bed by both readings and test each separately. |
| 27-1 | 282–287 CC | >5 | Base of recovery. Preserve the literal greater-than sign and classify partial. |
| 28-1 | 88–91 | 3 | Below CA7 and above CA16. Two chemical averages share the same bed. |
| 30-2 | 407–412 | 5 | Above the older US1. Both chemical populations belong to this interval in the second cast. |
| 37-1 | 143–150 | 7 | Bounded band between CA8 and CA15. |
| 39-2 | 232–239 | 7 | Separate from the Firiplaka ash above and Nisyros 4 below. Retain the second cast. |
| 53-1 | 482–487 | 5 | Below CA8 and above CA11, well above the Nisyros catcher. |

Use six complete internal beds inferred from the buried bands and the one explicit catcher minimum. The authors' shorthand “7–12 cm” misses shorter entries in the primary table. [S2](https://doi.org/10.1594/PANGAEA.937494) corroborates the horizon tops. The [S3a averages](https://doi.org/10.1594/PANGAEA.937662) and [S3b analyses](https://doi.org/10.1594/PANGAEA.937655) share sample intervals with the beds. The suffixes 2a/2b distinguish glass correlations. No individual thicknesses accompany them.

Keep the Table 3 coordinates. They differ from event positions by 0.9–9.6 m. Check against the named stations in Part 1 Fig. 1b. In PDF points from the upper left of printed p. 2, 25° and 27° E are at 197.2825 and 428.35959, 37° and 36° N at 398.52371 and 513.20068. The nearest green-dot offsets are 0.24–1.47 km using 89.5 and 111.1 km per degree. The largest, station 39, has a 2.1 m event difference. The station symbols alone cannot identify casts.

**M40/4-KL49**. Wulf §§4.2.1 and 6.10, Fig. 3 and Table 2 give 36°08′46.2″ N, 25°33′51.6″ E, consistent with the SSE site in Fig. 1 and 35 m from [Meteor station 65](https://www.pangaea.de/expeditions/events/M40/4?format=textfile) (36.14600° N, 25.56400° E, 827 m water depth). Keep only the fine black sand at 660–663.5 cm, above the USC1 and possible Megalo Vouno material at 663.5–668.5. Its bimodal glass matches the dacitic and andesitic components and [Kutterolf Part 2](https://doi.org/10.1029/2021GC010011) accepts the correlation. Wulf flags it with a question mark. Four nominally older 69–76 ka horizons overlie it in the interpolated chronology. Slow accumulation, erosion or a mistaken assignment could explain the mismatch. The 3.5 cm is an observed layer thickness conditional on attribution. Treat the section as partial and separately test omission and a mixing ceiling.

## Search limits and outstanding records

On 26 December 2026 UTC the search covered OpenAlex, Crossref, DataCite, PANGAEA, the Greek thesis archive, institutional and library copies, supplements, cruise registers and IODP publications. Terms included Upper Scoriae 2, Upper Scoria 2, US2, US2-A, USC2, Upper Scoriae Bank, Quarry Member, CA10, X-1, 54 ka, Kameni Line, Skaros, Tourlos, Thera, Therasia, Phira, Oia, Mellors, Druitt and the cast and basin names below. Greek searches included `Σαντορίνη ανώτερες σκωρίες Θήρας Σκάρος Θηρασία`, `Αιγαίο τέφρα πυρήνες λίμνη Σαντορίνη Τενάγη Φιλίππων τύρφη` and `ηφαιστειακή Αιγαίο ιζήματα γεωτρήσεις`. In Turkish, `Ege Denizi Santorini volkanik kül tabakası gölü turba sondajı` and `Santorini üst cüruf deniz sondaj volkanik kül Gölü Ege tefra` targeted western Anatolia. Some citation searches were rate limited. Search outcomes do not establish field absence.

| Route | Outcome |
|---|---|
| Caldera walls and older surveys | Inspected Druitt's text, tables, caption, section drawings and field appendix and Wulf's locality table, map and photographs. Only Skaros had a tabulated thickness with coordinates in this set. Searches for the 1988 Cambridge work, [Mellors & Sparks (1991)](https://doi.org/10.1007/BF00280225), the 1999 Geological Society memoir and native station files did not recover individual field tables for checking the remaining marks. The conference and publisher records alone contribute no readings. Seek the original survey sheets to resolve B scour, D05 and the dense Phira cluster. |
| Crete, KL51, LC21 and X-1 | Wulf Table 2 and Fig. 10 leave KL51 without a resolved USC2. Kutterolf Part 2 mentions LC21, but [Satow et al. (2015), Table 2](https://doi.org/10.1016/j.quascirev.2015.04.005) lists a **5 cm sediment sample** at 5.075–5.125 m, ca. 43 ka, then a 1 cm sample at 7.905–7.915 m, ca. 104 ka. The [2020 follow-up](https://doi.org/10.3390/quat3010006) targets Eemian S5. No attributable thickness found for LC21. Elsewhere Wulf's Aegean X-1 doublet needs separate upper chemistry and contacts. The former Ionian X-1 can instead be Stromboli Y-9. Exclude unsplit totals. |
| Karpathos, Kos, Yali, Marmara and Turkey | The [Greek thesis summary](https://doi.org/10.12681/eadd/61997) reports US1 amid turbidites at M-15-221, Y-4 at M-15-211 and work at PAG-12-10/13. No isolated US2 thickness in the summary. Separate nearby-age [Upper Nisyros pumice](https://doi.org/10.1016/j.quascirev.2021.107285) from Santorini. Turkish searches also returned Bronze Age work. |
| Northern peat and Balkan lakes | [Tenaghi Philippon](https://doi.org/10.1016/j.quascirev.2018.03.011) goes from contaminated TP05-14.50 to unidentified TP05-17.91 across the target age. [Ioannina's 46–4 ka study](https://doi.org/10.1002/jqs.3452) is younger. The [Ohrid and Prespa inventory](https://doi.org/10.5194/bg-7-3273-2010) supplied no assignable US2 bed. |
| [IODP 398](https://publications.iodp.org/proceedings/398/398title.html) | Checked the summary, indexed chapters and site pages U1589–U1600 for explicit US2 ties. [Pank et al. (2026)](https://doi.org/10.5194/egusphere-egu26-18317) report fingerprinting the Plinian succession, without a bed-to-hole table in the abstract. No borehole thickness is used. A released correlation table would justify revisiting individual visual logs, contacts and operator hole positions. |

Stop with these observations. Extending a regional range to each core or assigning anonymous ash by age would add false precision. Original rim logs, separately dated X-1 contacts and the 398 correlation table have the clearest paths to improving this case.

## Checks before fitting

The signed [inputs](provenance.json) and standard geographic, quadrant and distal partitions were fixed before seeing scores. The field alternatives below were specified separately. None changes the primary fit. Replay the evidence with `python -m benchmarks.verify_sources --case upper-scoriae-2` and the station, interval and phase checks with `python -m pytest -q tests/test_phases_schema.py -k upper_scoriae_2`.

### Which records control reach?

The paired checks use the same fitting policy, including point treatment of minima, across five fields. The [sensitivity table](sensitivity.csv) gives the primary regional-flanks result first, followed by crosswind, gap thinning, transport trend and smooth narrow. The latter four are diagnostic comparisons only. The method's internal branches can coincide where a guard is inactive. Each comparison refits with the indicated change, without resplitting or tuning on test sites. The table records numerical checks, the median bulk integral on a **coarse** 32-azimuth by 65-radius grid, percent change from that model's baseline, areas above 4 and 16 cm in km², outer 4 cm crossings on eight bearings in equal-area km and local median cm at five fixed stations. Use the signed production grid for published volumes. The scenarios test sensitivity to field decisions. They have no assigned probabilities.

- `register` uses the nine check landmarks instead of the ten controls to move every mapped dot and the vent together. `gvp` moves only the vent to 25.396° E, 36.404° N. `skaros84` swaps the plotted D05 into the fit in place of the later section.
- `lo09` and `hi09` take the two endpoints of the western bed. `kl-ceiling` treats the upper black sand as a ceiling if mixed. `outer-ceilings` does the same for P39-2 and P53-1 in case of focusing.
- The omission column lists the exact records removed. `partial` removes all partial sections, `Phira` the central cliff cluster, `west` the three western island points, `edge` the farthest two cores and `no-rim` the 15 map-only readings. Single omissions include the catcher, the ambiguous sand, the western and far eastern cores, the closest named section, the highest retained minimum and the small island. Flag changes exceeding 20% as particularly consequential for this comparison.

All 100 numerical checks passed. On this grid the primary integral is 11.34 km³. Crosswind, gap thinning and transport trend give the same baseline. Smooth narrow gives 15.35 km³ and an eastern 4 cm reach of 193 km versus 151 km. Shared predictions reflect shared model components.

| Assumption varied | Coarse primary km³ | Change |
|---|---:|---:|
| Exclude KL49 | 15.08 | +33% |
| Retain KL49 as a ceiling | 8.60 | −24% |
| Exclude P53-1 | 8.56 | −24% |
| Exclude P53-1 and P39-2 | 5.31 | −53% |
| Treat those two beds as ceilings | 4.98 | −56% |
| Exclude P09-1 | 6.20 | −45% |
| Exclude western island stations D14–16 | 15.39 | +36% |
| Retain only the tabulated stations | 7.83 | −31% |

P09-1 changes the western 4 cm reach from 18 to 168 km. Choosing either interval endpoint instead changes volume by less than 1%. Shared registration, using the GVP vent or substituting D05 changes volume by less than 2% each. The GVP vent still lowers the fitted Skaros thickness from 64 to 42 cm. Removing all partial sections increases volume by only 3% yet nearly doubles the 16 cm area (183 to 341 km²). Land measurements matter for the shape even where the distal integral barely changes.


**Exploratory check.** After noticing the detached 8 cm loop, I repeated the P09-1 omission with the full 193 × 240 grid. With the same model and all other rows fixed, the western loop disappears. Due west the 8 cm reach falls from 101 to 10 km and the 4 cm reach from 168 to 18 km. The total area inside 8 cm falls from 5,263 to 470 km² and median volume to 6.21 km³. Retain the core because it is a located, buried, chemically correlated bed. Test the apparent offshore thickening with further sites between that core and Crete.

### Interpreting the [three-scale reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/upper-scoriae-2/results/angular-reach+regional-flanks/README.md)

**Provisional volume.** The whole-Earth median field integrates to **11.33 km³** of bulk fall. Pointwise quartile surfaces integrate to 3.81 and 38.63 km³. No joint volume interval is available. The independent numerical integrals both round to 11.33 km³. Applying [the survey extent calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/survey_extent.py) to the signed grid puts 96.7% of the median volume outside the station convex hull and 68.3% beyond P53-1's radius (149 km). The 100° gap clockwise from 267.5° holds 24.5%. These regions overlap.

- **Full deposit.** The 4 cm envelope covers 53,177 km², reaches 172 km WSW and contains 23 sites. It just misses 5 cm at P53-1 east of the vent (3.93 cm fitted) and encloses thinner P28-1 and KL49. At 2, 1 and 0.5 cm all sites are inside. No observation tests those outer edges. The eastward continuation of ash into the Dodecanese is well supported relative to the broad western extension or inferred reach over Crete.
- **Intermediate.** The nearly circular 16 cm line reaches 8.1 km and includes all rim sites. At 8 cm the area increases from 181 to 5,263 km². Two loops appear. The western one accounts for about 4,304 km² and extends beyond the intermediate frame. It contains no measured site. P09-1 lies between the loops at 7.89 cm fitted against 12–13 cm observed. The apparent secondary maximum needs more western cores before it can support a dispersal interpretation.
- **Proximal.** The 32 cm line contains all seven readings reaching that threshold. The 64 cm line misses D06 (53.3 cm fitted against at least 75) and includes SAN15-27 (64.2 against 50). It passes very close to Skaros. That assignment is sensitive to location. A peak of 110 cm inside the caldera has no local field check. The steep thinning, Quaternary changes to the islands and unresolved scour limit interpretation of the near-circular inner lines.

[Kutterolf et al., Part 2](https://doi.org/10.1029/2021GC010011), Table 1 and Fig. 5b, give 5.8 km³ bulk fall (3.6 km³ dense rock equivalent), excluding proximal flows. Their minimum 3 cm footprint is only 11,000 km². These estimates share core data. The larger footprint here even at 4 cm illustrates the effect of lateral extrapolation. In the [thinning comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/upper-scoriae-2/results/angular-reach+regional-flanks/volume-methods/volume-methods.csv), nine supported levels stop at 11.31 cm, before the detached 8 cm loop appears. The multi-segment exponential gives 0.20 km³. The power law and Weibull both give 71.27 km³ on Earth. Their agreement reflects an unidentified Weibull scale, with divergent infinite-plane tails for both fits. None resolves the distal uncertainty.

### Prediction with stations withheld

Each score averages over folds containing the relevant observation type. Independent refits reproduced the [eight fold records](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/upper-scoriae-2/results/angular-reach+regional-flanks/folds.csv) on the fixed splits. The 95% intervals cover all 11 measured beds geographically and by quadrant, and all five distal measurements. The corresponding mean 50% coverages are only 43%, 35% and 40%. Measured negative log losses are 0.956, 0.944 and 1.901. One-sided losses for the preserved minima are 1.223, 1.139 and 1.362. The P09-1 interval receives 0.45% geographic probability and 0.40% by quadrant.

The distal test repeats the eastern geographic fold. Its predictive medians of 3.07, 2.84, 1.49, 0.53 and 0.22 cm for P30-2, P28-1, P37-1, P39-2 and P53-1 all fall below the respective 5, 3, 7, 7 and 5 cm measurements. The probability of exceeding 5 cm at P27-1 is 26%. Wide intervals accommodate severe underprediction. Do not infer reliable distal thickness from nominal 95% coverage.
