# Pelée P1 · Reading the survey maps

[Section audit](README.md) · [2012 marks](marks.csv) · [1989 marks](legacy.csv) · [Field diagrams A](stations-A.png) · [C](stations-C.png) · [B](stations-B.png) · [T](stations-T.png)

## Sources and image coordinates

The 27 December 2026 UTC transcription used the journal editions below. [Source hashes](provenance.json) identify the inspected copies by short local aliases. Work from a lawfully held copy to see the typography and contacts. The redrawn sheets identify the original marks without distributing publisher figures. This is a visual self-check. An independent reading of crowded symbols and the unpublished field sheets would be useful.

Use a top-left origin, x right, y down, with the upper left native pixel extending from 0 to 1. Coordinates are rounded estimates of symbol centres. The Fig. 1 graticule, town diamonds, crosses and summit symbols, boxed contour numbers, flow boundaries and grain-size plots have different roles from the measurement marks.

| PDF alias | Source page and symbol | Working coordinates |
|---|---|---|
| pelee.pdf | [Carazzo et al. 2012](https://doi.org/10.1007/s00445-012-0655-4), pp. 2188, 2193, 2194. Fig. 1 numbered dots, Fig. 4 contacts, Fig. 5 open circles only | Embedded 650 × 789, 650 × 370 and 762 × 779 grey rasters, respectively. Multiply both axes by two, keeping the full frames. A and C share the last image. |
| bard.pdf | [Bardintzeff et al. 1989](https://doi.org/10.1016/0377-0273%2889%2990028-0), pp. 36–37. Fig. 1 dots and Table 1 | PDF page 2 at 144 dpi, 1,066 × 1,498. Subtract (65, 625). The northern site B26 is above this origin, at y = −14. |
| boud.pdf | [Traineau et al. 1989](https://doi.org/10.1016/0377-0273%2889%2990027-9), p. 22. Fig. 3 dots, Th P1 panel | PDF page 6 at 360 dpi. Clip to rectangle (40, 155, 234, 340) in PDF page points. Result 970 × 925. |
| wt.pdf | [Westercamp and Traineau 1983](https://doi.org/10.1016/0377-0273%2883%2990066-5), Fig. 5h | Historical comparison. No recoverable additional station labels in that panel. |
| marpdf.pdf | [Villemant et al. 2022](https://doi.org/10.3389/feart.2022.767485), especially Figs. 3, 9–10 | Offshore correlation check only. |

### Inspect the actual marks locally

In the directory containing the three map PDFs under the aliases above, use PyMuPDF and Pillow. Set `audit` to this audit directory. This recipe writes unmarked frames, marked copies and nearest-neighbour reading pairs to a local inspection folder. It preserves neighbours on either side of each mark. The C series uses the lower panel of the same page. The log and index images use the same full-frame convention as the map picks.

```python
from pathlib import Path
import csv, hashlib, json
import fitz
from PIL import Image, ImageDraw, ImageOps

audit = Path("data/audits/pelee-p1")
out = Path("private-inspection")
out.mkdir(exist_ok=True)
receipt = json.loads((audit / "provenance.json").read_bytes())
def load(name):
    path = Path(name + ".pdf")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["source_sha256"][path.name]
    return fitz.open(path)

def grey(pix):
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)

doc = load("pelee")
for number, stem in [(28, "index"), (238, "logs"), (254, "falls")]:
    im = grey(fitz.Pixmap(doc, number))
    if im.getpixel((3, 3)) < 126:
        im = ImageOps.invert(im)
    im.resize((2*im.width, 2*im.height), Image.Resampling.NEAREST).save(out / (stem + ".png"))

def field(name, page, scale, clip=None):
    pdf = load(name)
    return grey(pdf[page-1].get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, colorspace=fitz.csGRAY))

frames = {"AC": Image.open(out / "falls.png"), "B": field("bard", 2, 2),
          "T": field("boud", 6, 5, fitz.Rect(40, 155, 234, 340))}
for panel, im in frames.items():
    table = "marks.csv" if panel == "AC" else "legacy.csv"
    marked = im.convert("RGB")
    draw = ImageDraw.Draw(marked)
    im.save(out / (panel + "-original.png"))
    for row in csv.DictReader((audit / table).open()):
        key = row["Mark"]
        if key[0] not in panel:
            continue
        x, y = int(row["X"]), int(row["Y"])
        if panel == "B":
            x, y = x + 65, y + 625
        ink = "#df4217" if row["SectionID"] else "#216eaa"
        r = 11 if panel == "T" else 7
        draw.ellipse((x-r, y-r, x+r, y+r), outline=ink, width=2)
        draw.text((x+r, y-r-8), key, fill=ink)
        box = (x-72, y-52, x+72, y+52)
        card = Image.new("RGB", (288, 104))
        card.paste(im.crop(box), (0, 0))
        card.paste(marked.crop(box), (144, 0))
        card.resize((1152, 416), Image.Resampling.NEAREST).save(out / (key.replace("/", "_") + ".png"))
    marked.save(out / (panel + "-marked.png"))
```

## Placement checks

Use Fig. 1 as the common station frame. Fit independent two-output least-squares maps from `[x1, y1, 1]` to the A and C frames from the 21 [non-fallout controls](ties.csv). All control windows were checked for actual marks. Coefficients rounded here are for inspection. Refit from the integer picks for exact replay.

| Panel | x coefficient pair | y coefficient pair | translation | RMS / worst leave-one-out |
|---|---|---|---|---|
| A | 0.617999, −0.000836 | 0.000286, 0.618875 | 0.761754, 1.027103 | 0.75 / 1.80 |
| C | 0.618577, −0.000285 | 0.000250, 0.617382 | −0.336432, 782.773500 | 0.81 / 2.24 |

Residuals use doubled Fig. 5 units, about 20.9 m each. Station 92 has the worst deletion error in both panels, about 38 and 47 m. The open circles span roughly 8–10 units. The outer western and southern A marks at 15, 16, 22, 20, 23, 101, 100, 78, 46, 45, 47, 74, 38, 113 and 79 and C101 lie outside the controls’ convex hull. Their numbered Fig. 1 matches provide a further check. Median and maximum discrepancies across the 57 original picks are 15.9 and 39.4 m. Those figures measure alignment within the study.

For example, invert A10 (262, 418) and C10 (261, 1199). The predictions (422.40, 674.33) and (422.21, 674.37) are 2.6 m apart. Both overlay the same Fig. 1 dot (423, 674). Adopt that dot for both units and the log, at 61.191925° W, 14.805815° N. Review the symbol and site number together. At 15/80 prefer the northern of two touching dots for A15. At 102/103 prefer the eastern dot for the paired A and C marks. A43 and C43 coincide to 3.8 m. The eastern open C circle at 42 is distinct. The 44 dot is too close for confident discrimination by geometry alone. The log and sample decisions at 12, 12a, 47, 8 and 101 are in the [section audit](README.md#logs-and-section-arithmetic).

### Absolute position

The printed frame changes at about x = 644 for 61°10′ W and y = 404 and 1118 for 14°50′ and 14°45′ N. The graphic 5 km bar spans about 387 working units. Assuming local north up gives 12.92 m per unit on either axis. The historical datum is unspecified. Direct use of the printed graticule puts site 23 in the sea. Use one island-wide translation, with no individual snapping.

1. Compare the [western shore picks](coasts.csv) with the [GLO-30 tile](terrain.json) in local east/north metres. Use the original tile posts at −62 + column/3600, 15 − row/3600. Select positive posts touching nonpositive terrain in their 3 × 3 neighbourhood. Use the tile window with row < 1400 and column ≥ 2500.
2. Minimize the vector of nearest-edge distances using SciPy least squares starting at zero translation, with soft L1 loss and 50 m scale. Of 77 traces, (135, 755) and (539, 1167) fail a 70 m first-pass residual screen near printed labels. Repeat with the other 75. The solution is 136.8 m east and 442.0 m north. Median residual is 15 m and the maximum is 61 m after screening. Use the rounded shift for the sites and summit alike.
3. For Fig. 1 coordinates `x, y`, use `lon = −61 − 10/60 + ((x − 644) × 5000/387 + 137)/107620` and `lat = 14 + 50/60 − (y − 404)/(12 × 714) + 442/110648`. Summit cross (635, 637) gives −61.166474, 14.810134. The modern DEM peak near −61.16528, 14.80889 is about 190 m away. No separate vent correction. Distances at 10, 47 and 101 are approximately 2.78, 5.07 and 4.76 km against Table 1’s 2.75, 5.20 and 4.75 km.
4. The independent northern edge check uses native Fig. 1 pairs (double them before applying the transform). Nearest-edge errors have median 82 m and maximum 386 m. Allow several hundred metres of absolute error, especially away from the western calibration. The number of decimals serves repeatability.

```text
125,146 142,114 152,101 185,94 212,78 244,64 260,45 309,42 335,33
390,29 405,37 429,32 456,52 492,69 529,65 557,78 594,95 612,111
```

Full-resolution GSHHG gives a different west-coast alignment, with a roughly 0.6 km westward adjustment that would strand several stations offshore against the independent terrain grid. Use the GLO-30 sea edge for the local observation atlas (above 0.5 m on the interpolated integral-metre grid). It is a modern display proxy. Small shoreline details, changes since the eruption and tree heights remain unresolved. Regional locators and standard model plots retain the repository basemaps. [Terrain receipt, bounds, rights and rebuild command](terrain.json).

### Earlier stations

For B use the Fig. 1 summit triangle (453, 239), north arrow and scale of 71 working units per 2 km. Add `[(x − 453) × 2000/71/107620, (239 − y) × 2000/71/110648]` to the common summit. B15 at (293, 299) gives (−61.208353, 14.794859), about 4.82 km versus 4.9 in Table 1. Across 23 dots the absolute radial disagreement has median 72 m and maximum 254 m at B18. This checks distance only. B54 is near the modern shoreline. Retain the mark as printed.

For T fit the same affine form as A and C to the B equivalents in [legacy.csv](legacy.csv) using T21, T20, T45, T25, T26, T17, T13, T12 and T58. The coefficient pairs are (0.634892, −0.000350), (−0.007413, 0.637707) and (184.09426, −71.93752). Convert the predicted B position as above. T01 becomes (278.01, 96.36) in B and (−61.212278, 14.846447). RMS fit error is 99 m, with a maximum of 164 m. Worst leave-one-out error is 450 m. All 15 accepted T positions lie outside the nine matched dots’ convex hull. Three further withheld matches T03, T33 and T46 are 60, 76 and 69 m from their B counterparts. Treat T as approximate, with greater uncertainty at the southern and northwestern edges.

B57 at Reysert gives 43 cm where T03 indicates 40. B54 at Fond Canonville and T17 agree at 150. B18 at Fond St Denis gives >12 near T33’s 50. Preserve the numbered table and use the smaller secure floor for the last pair. B15 at Grande Savane and B5 at Morne Ponce add 150 and 55 cm. B44’s printed 1,500 cm at Prêcheur is a flow. Other B groups comprise Grande Savane (1–4 as listed, 47–49, 52–53), Ajoupa Bouillon (22–23), Habitation Bellevue (25–26), Morne Lénard (32–35), Leyritz (38) and Aileron (41, 42, 59). The symbol at T07 is obscured by the boundary hatch and its operator is uncertain. Keep the candidate only. The nearest cross-era pairs can represent different exposures of the same roadside succession. Their separate publication IDs and uncertain locations do not establish co-location. No cross-era addition. Test omission of the six older entries within 350 m of a 2012 station.

### Recheck

The second reading used projected Fig. 1 positions on both fall panels and rendered 1989 dot overlays. The initial visual pass tentatively read 120 without an operator at A47 and left A101 without a clear number. The enlargement and Table 1 resolved these as described above. A8 remains open. At 42 and 73 the figure reads 130 on both passes. In T the adjacent or superposed digits at the flow boundary remain the least secure. Retain the literal candidates for future inspection. Refit the controls, reproduce coordinates and test section arithmetic with the following commands from the repository root.

```sh
python -m pytest -q tests/test_phases_schema.py -k pelee_p1
python -m benchmarks.minimum_fit_inputs --phase-sums pelee-p1
python -m benchmarks.verify_sources --case pelee-p1
```

## Search record

Checked 27 December 2026 UTC. The evidence search used the paper collection, linked references, Crossref and DataCite metadata, HAL records, Expedition 340 site chapters and the Villemant et al. synthesis. Search terms combined the volcano, age, location and archive names below. Most OpenAlex free-text requests were rate limited. Results describe what could be verified in this search.

| Target | Terms and follow-up | Decision |
|---|---|---|
| Primary observations | Montagne Pelée, Mt Pelee, Martinique, P1, AD 1300, 650 BP, P1A, P1C, BU1, HVPF1, Grande Savane, Prêcheur, Carazzo, Traineau, Villemant, Martel, thickness, sampling, sites, phreatic ash, pumice fall, *ponces*, *coupe*, *cendres*, *épaisseur des retombées* | Carazzo pp. 2190–2195 and Fig. 11, Traineau pp. 20–23 and Bardintzeff pp. 35–38 supply the field evidence. The nine-row and 26-row sample tables cover selections. No complete coordinate or thickness workbook found. |
| Older and younger units | P2 AD 280, P3, P5, 1902, *retombées ponceuses*, *paléosol*, *éruption phréatique*, Le Prêcheur, Saint-Pierre | Check the original grading and soil argument in Carazzo pp. 2199–2200. [P2 study](https://doi.org/10.1007/s00445-018-1265-6) and the historic phreatic surveys concern other events. The later hazard and dispersal modelling records do not establish new measurements. |
| Terrestrial and receiving archives | Lesser Antilles, Martinique, Dominica, Guadeloupe, Barbados, Grenada Basin, lake, peat, bog, archaeology, borehole, *lac*, *tourbière*, *forage*, *carottes marines*, *sédiments*, *couche de cendres*, *ponces P1 650 ans* | No additional terrestrial sequence with both a local P1 attribution and a measured primary bed was verified. A geochemical occurrence or modelled ash footprint cannot supply a thickness. |
| Marine | U1397A, U1399A, U1401A, CARMAR-4, CAR-MAR, Le Friant, Solaro, Villemant, IODP 340, tephrochronology, marine core, *carottes sédimentaires*, *téphra* | [Villemant et al.](https://doi.org/10.3389/feart.2022.767485) compare the four archives. Approximate chronological resolution at U1397A and U1399A is 1 and 4 kyr, respectively. Fig. 9 and the text gave no uniquely measured P1 fall. No marine zeros or assigned ages by simple interpolation. |

### Hole positions checked and withheld

| Register | Shipboard position | Reason to withhold |
|---|---|---|
| [340-U1397A](https://publications.iodp.org/proceedings/340/107/107_t1.htm) | 14°54.4081′ N, 61°25.3530′ W | Tephra and gravity-flow beds. No unique P1 match located. |
| [340-U1399A](https://publications.iodp.org/proceedings/340/109/109_t1.htm) | 14°23.2419′ N, 61°42.6883′ W | Age resolution and remobilization prevent a thickness assignment. |
| [340-U1401A](https://publications.iodp.org/proceedings/340/111/111_t1.htm) | 14°39.0991′ N, 61°25.0797′ W | [Subunit A-1](https://publications.iodp.org/proceedings/340/111/111_3.htm) contains surface volcanic sand, possibly historic, including mixed clasts. It cannot serve as P1 thickness. |

**Reopening priorities.** The [Solaro et al. U1401A paper](https://doi.org/10.1016/j.jvolgeores.2020.107001) was available here through its [abstract](https://hal.science/hal-03014565) and the later synthesis. Full manuscript retrieval returned HTTP 403. Check its upper-core logs and correlation tables before assigning a western distal point. Carazzo et al. cite supplementary calculations for eruption dynamics. The publisher’s supplement was inaccessible and a complete site table there remains unverified. A BRGM report search also encountered maintenance. Seek the authors’ station coordinates, BU1-specific measurements, the 12/12a contacts, a key to the 42–44 cluster and the missing A8 label. These could change totals or attribution. Further searches for undated ash or regional contour compilations have much lower value without such a crosswalk.
