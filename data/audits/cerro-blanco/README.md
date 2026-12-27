# Cerro Blanco · Southern Puna, Argentina

This reconstruction covers the caldera-forming eruption at about 4.2 ka cal BP. It combines the alternating basal lapilli and ash (CB21) with the sustained Plinian ash (CB22). Five logs resolve both beds. Eight stations supply one local fall thickness each. Two distal logs preserve only CB22 and three sections give minima under ignimbrite. That makes **18 sections, 15 complete and 3 partial**, from 23 phase rows.

[Reported thicknesses](../../inputs/cerro-blanco-reported.csv) · [Fitting input](../../inputs/cerro-blanco-fitting.csv) · [Disjoint beds](../../inputs/cerro-blanco-phases.csv) · [Source hashes](provenance.json) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-blanco) · [Reconstruction](../../../eruptions/cerro-blanco/README.md)

![Sections by distance with logged beds and alternative map readings](sections.png)

## Which eruption and which beds?

[Fernandez-Turiel et al. (2019)](https://doi.org/10.3989/egeol.43438.515), here FT19, correlate the basal and sustained falls with the same Plinian column (Table 1, Figs. 6–8 and pp. 21–26). We use its whole syn-caldera CB2 fall. Interruptions by the CB23 current can remove or replace the upper fall. The reconstruction excludes the CB23 ignimbrite itself and the earlier CB1 block-and-ash flows.

FT19 discuss a longer eruptive sequence. They lack a direct date for the later dome-related CB32 Vulcanian and phreatomagmatic beds at CB09–12. Their **3–30 cm** describes the layers as a group. It gives no local total. [Báez et al. (2024)](https://doi.org/10.1016/j.jsames.2023.104745), Table 1, §5.2 and conclusions, distinguish the V1a caldera event from a later, similar V1b fall at about 3.5 ka. [Báez and de Silva (2026)](https://doi.org/10.5027/andgeov53n3-3853), pp. 545–547, also distinguish the large eruption from smaller Holocene events. Neither the similar chemistry nor the later position ties CB32 to the dated column or securely to V1b. Keep the dome eruptions separate. Exclude older Campo de la Piedra Pómez, Cueros de Purulla and Bolsón de Fiambalá products, as well as V0 and V2.

**Age and vent.** [Supplementary Tables S1–S4](https://doi.org/10.20350/digitalCSIC/8629) give a calibrated age of 4410–4150 cal BP (94.9%) on charred material within CB23 at Laguna Aguada Alumbrera, CB-0102C. At Las Papas the charred material CB118A beneath the ignimbrite gives 4440–4240 cal BP (91.1%). T-17 peat below ash at Arroyo Las Perillas gives an older constraint, 4880–4780 cal BP (53.3%). Use the authors' approximate 4.2 ka event age. Table S3 lists a 4,300 m vent at easting 623200 and northing 7036355 m. Interpreting these as WGS84 UTM 19S places the vent on the caldera at 67.76061941° W, 26.78881023° S. Its geodesic distances to CB01, CB37, CB46 and CB54 are 10.87, 155.18, 200 and 369.11 km, close to 11, 155, 200 and 370 km in Fig. 6.

## From field records to section totals

The [sample register](register.csv) indexes all 61 CB2 entries on sheet **1 Samples** of two DIGITAL.CSIC workbooks by Fernandez-Turiel, Rejas, Pérez-Torrado, Saavedra Alonso and Rodriguez-Gonzalez (2018). G denotes [glass chemistry](https://doi.org/10.20350/digitalCSIC/8553), S [particle size](https://doi.org/10.20350/digitalCSIC/8554). The suffix is the one-based workbook row. We selected sample IDs, IGSNs, coordinates and unit codes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), grouped them by section and added distances and decisions. Treat the coordinates as WGS84 and retain the authors' fixes even when they shifted a symbol for legibility. The decimal places identify the record, without implying sub-metre accuracy.

The sample sheets supply localities and facies. The chemistry, grain-size and supplementary tables give no corresponding station thickness column. We therefore measured only the missing field from the original section logs and labelled measurement symbols. Neither modelled thickness nor a point on an isopach enters the data.

### Reading the sections

The [log ledger](logs.csv) records the 25 fall polygons of Fig. 6, p. 11, including the rejected sections. In the original 610 × 780 pt PDF, coordinates start at the upper left and increase right and down. The scale beside CB01 spans 108.6 pt for 2 m. Multiply the vertical outline height by 100/54.31 and round to the nearest cm. Use the uninterrupted grey field for CB21 and the white dotted field for CB22. Count neither the patterned ignimbrite nor orange sediment above the ash. The scale stops applying across the proximal column breaks, all above the fall. The resulting 5–26 cm basal range agrees with the text on p. 7. The 1–3 cm in the Fig. 7 caption describes individual laminae.

| Section | CB21 + CB22 in cm | Fig. 8b in cm | Decision from Fig. 6 and the photographs in Fig. 7 |
|---|---:|---:|---|
| CB01, CB118, CB116 | 26, 6, 10 basal only | — | Grey bed below the current at each site. Palaeosol at CB01 and CB118, alluvium at CB116. Keep three minima. |
| CB37 | 5 + 40 | 40 | Palaeosol to alluvial cover. Preserve the logged basal bed once. |
| CB38 | 5 + 13 | 20 | Palaeosol to reworked cap. Panel a separates primary ash from the overlying redeposited ash. |
| CB39 | 7 + 50 | 57 | Both beds between palaeosol and colluvium. |
| CB40 | 12 + 20 | 32 | Panel b shows the pair between alluvial units. |
| CB41 | 12 + 30 | 50 | Use the pair between alluvial units, excluding the cover. |
| CB53 | 20 upper alone | 8 | Palaeosol below and loess above. The log resolves just the massive bed. Test the conflicting map value separately. |
| CB54 | 20 upper alone | 15 | The logged bed rests on soil. Panel i explicitly describes CB22 alone, consistent with the text at 370 km. Exclude the cover. |

CB116A and CB118B are coded CB22 in G40 and G41. The grey symbol, stratigraphic position against CB23, local thicknesses and FT19 account of the current over CB21 favour a basal interpretation. Mark both assignments ambiguous. Reassigning them individually would leave the minima unchanged. The fitting table uses the repository's point-at-minimum rule and preserves the original threshold for evaluation. The other seven logged sections describe local columns with both bounding units. An absent basal layer beyond the range of mapped CB21 need not indicate truncation. No literal zero fills any gap.

The [24 labelled blue circles](marks.csv) of Fig. 8b, p. 13, carry metres. M01–06, M08 and M24 supply the eight unpartitioned local totals. The caption identifies CB21 and CB22 together. The text introducing the model refers to CB22 alone and the map matches only the upper bed at CB37. At CB39 and CB40 it matches the sums exactly. We favour the explicit field-map caption for the local package, with lower confidence where individual contacts are absent. CB06 has samples from both units at one fix (G39 and G58). At the other seven, sampling CB22 for chemistry or grain size does not establish that the measured fall omitted an earlier bed. Treat these surveyed totals as complete by inference, with no guessed extra bed. Test their removal, the effect of a missed onset and the alternate map readings below. The station named CB22 is distinct from the subunit code.

### Matching the symbols

Fit longitude and latitude separately on PDF x, y and a constant using the ten rows labelled `fit` in the marks table. This gives approximately

```text
lon =  0.01000910 x + 0.00000088 y − 68.84594
lat = −0.00000061 x − 0.01000801 y − 21.63728
```

Eight of nine other register matches fall within 30 m. M10 lies 794 m from CB38 within the approximately 1.8 km radius of the blue symbol. The adjacent M09 lies 9 m from CB37. The section inset independently labels both, with CB38 to the west. **Use each named log and its own register position.** The 240 m spacing and the two different stratigraphic records rule out merging. M04 and M05 touch too. The southern dot matches CB18 (60 cm), the northern CB19 (30 cm). Fig. 8a repeats the survey at lower resolution. The two fall units are separated in the logs of one section, with zero coordinate offset there. No pairs were made by proximity across maps.

For Fig. 6 use the inset ticks at 286.8 and 128.4 pt for 68° W and 26° S with about 52 pt per degree. The red symbols cover several kilometres. Use the inset to confirm identities and bearings only. CB53 has a printed radius of 338 km, but both registers, its position on both maps and the vent give about 239 km. CB114 also has a radius discrepancy (34 versus about 58 km) and shows only current deposits above alluvium. CB02 and TO - 1 record a fall occurrence without a secure local thickness. The remaining unpaired CB23 samples locate currents only. Retain these leads in the register.

## Remobilization and the search for other sites

FT19 mapped apparent thickening around Tafí. Báez and de Silva (2026), Figs. 1–6, demonstrate that runoff could instead stack stratified, crystal-rich material (tsT) and thin-bedded ash (tbT) in the channels. Shared glass chemistry and good shard preservation can survive this process. A lahar thickness is neither a lower nor an upper limit on fallout at the section.

* **Tafí Valley, M14–21.** Withhold all eight marks. The Fig. 6 pairs at CB44, CB45, CB47 and CB50 reach 228, 310, 130 and 50 cm. The anomalous thicknesses, paired facies and drainage setting make direct fallout unsafe to infer. M15 and M18 have only tentative section assignments. M19–21 lack unique sample ties. CB46 deserves separate scrutiny. The coordinates match T-17, and peat could trap primary ash. But Fig. 7h and the log show a 10 + 30 cm pair beneath alluvium, unlike the single massive facies identified as primary in the 2026 study. The map reads 60 cm. We cannot isolate a primary component confidently.
* **The newer transect.** CBT5 and CBT7 are the authors' remobilized examples. At CBT6, Fig. 2B shows two separate massive ash beds in peat. The authors leave the two-eruption question open. There is no basis for assigning either bed to the CB46 coordinate. The north-down detail, inset drainage and 2,780 m elevation could not be reconciled to a unique section fix in a terrain check. Seek coordinates, contact heights and an independent V1a identification here and at Las Carreras CA2/CA3. Keep both CBT6 beds out until resolved.
* **East of the caldera.** At M07 (sample CB3401) the literal label is `100` in a map keyed to metres. The adjacent curve is no substitute for a decimal point. The metre-scale Cuesta de Randolfo exposure in the later survey (Fig. 5) also demonstrates secondary deposition in this sector. It is not a proven match. Withhold M07. At CB36, 38 km south of that fix, the separate 0.34 m symbol and ash sample agree in position. Nothing identifies it with the rejected outcrop.
* **Santa María.** Retain CB37–41 provisionally. These smaller sections lie outside the re-examined Tafí channel network. FT19 describe nonerosive contacts between a parallel basal stack and massive ash, including a distinct reworked cap at CB38. They do not report the diagnostic load structures, cross-stratification or lenticular channel thickening at these five sites. Bedding alone cannot settle the origin. The 2026 paper challenges this facies interpretation more widely, so the sensitivity test removes all five, including the sections with soil contacts. Re-examine the sedimentary structures before using these to infer a secondary maximum.

**Search record, 27 December 2026 UTC.** Checked the catalogue for an existing CBVC, Cerro Blanco, CBS or V1a case. The southern Central Volcanic Zone was a gap. Searched the paper library, Crossref, DataCite, DIGITAL.CSIC and accessible repository records including Zaragoza. OpenAlex and CONICET retrieval was incomplete. Traced the FT19 supplements and later studies in both directions. The [Tafí and Santa María chronology](https://doi.org/10.1017/qua.2019.78) abstract and chemistry supplement and the [2024 profiles](https://zaguan.unizar.es/record/132429/files/texto_completo.pdf) help distinguish V1a, V1b and V2. They gave no further independent primary thickness and verified location pair. [Abra del Toro](https://doi.org/10.1016/j.jasrep.2022.103629) and its [field abstract](https://doi.org/10.5194/egusphere-egu23-862) describe a shelter fill transported by wind. The approximate metre in the surroundings has no single section tie.

| Search direction | Representative searches | Outcome |
|---|---|---|
| Volcano and contacts | `Cerro Blanco erupción 4.2 ka Puna Argentina tefra`, `cenizas Cerro Blanco Puna 4200 estratigrafía tefra depósitos espesor`, Cerro Blanco fallout, distal lahars | FT19 surveyed sites, G and S sample positions, later facies reassessment. |
| Intermontane valleys and wetlands | `tefra ceniza Laguna turbera testigos perforación Tafí del Valle Santiago del Estero Argentina ceniza`, Buey Muerto, El Paso, Alemanía, Yocavil, Las Carreras, V1a, V1b | Tafí exclusions above. No securely geolocated new primary bed from the other regional correlations. |
| Lakes and peat farther afield | `tephra Holocene NW Argentina ash cores Laguna Grande Laguna del Peinado Cerro Blanco Puna`, `cinza vulcânica holoceno testemunho lago turfeira sul brasil Cerro Blanco` | No additional measured and independently identified 4.2 ka CB2 bed found. |
| Boreholes and cruises | `tefra ceniza testigos laguna turbera Cerro Blanco perforaciones núcleo marino Argentina Catamarca`, `Cerro Blanco ODP IODP marine sediment cores Argentina Atlantic tephra` | No leg, site and hole with a defensible thickness to enter or relocate. The unsampled sectors remain open. |

## How much of the map is constrained?

The mapped bulk volume is **98.21 km³**. Only **11.45 km³** lies inside the 22.6 cm anchor. The segmented continuation contributes **86.76 km³ (88.3%)** with sparse bracketing. About 89% of the mapped integral lies outside the station hull and 71% beyond the farthest station radius. These fractions overlap. The native field integrates to 44.77 km³. The pointwise quartile maps give 22.41 and 154.1 km³ without a joint interval. The [other thinning laws](../../../eruptions/cerro-blanco/results/steered-phase-shapes/volume-methods/volume-methods.csv) range from about 34 km³ for Weibull to over 37,000 km³ for the power law. Its very slow distal decay makes the latter physically implausible. FT19's 171.9 km³ Weibull result (Table S4) uses a different footprint including the disputed thickening.

The 32 cm outline surrounds much of the proximal cluster and narrows to the west. It stops about 135 km east even though four Santa María totals and CB55 meet or exceed 32 cm. It encompasses two thinner readings. The 16 cm outline extends 371 km east but misses the southeastern CB54. The smooth field cannot resolve CB37 and CB38 at their 240 m separation or the 40 cm at CB55 (18.2 cm mapped). Nothing constrains the shape across the western gap of nearly 160°. The absence of large inward bends at the displayed levels gives little reassurance there.

**Holdouts.** The [nine folds](../../../eruptions/cerro-blanco/results/steered-phase-shapes/folds.csv) use the frozen geographic, quadrant and distance partitions. The respective measured negative log losses are 1.337, 1.407 and 1.791 with mean absolute log errors 0.720, 0.914 and 1.615. All measured beds fell inside their nominal 95% intervals, but the intervals are very broad. Withhold the five outer sites and the native medians for CB53, CB55 and CB54 fall to 4.05, 3.68 and 1.33 cm against 20, 40 and 20 cm. CB54 alone spans about 0.007–246 cm. The three minima score separately by exceedance (0.253 geographic, 0.421 quadrant). CB21 has six certain sites and CB22 seven. Each falls below the eight needed for even one independently mapped package. The phase table retains their evidence.

### Sensitivity

The [42 comparisons including baseline](sensitivity.csv) use the stock accelerated fit, a 720 by 193 evaluation grid and the same segmented rule. Baseline volume agrees to 0.01 km³. The prespecified flags were changes above 10% in mapped volume or a factor of two in predicted thickness at any original section. Reach is the longest crossing in any direction. LargestFactor compares mapped medians in either direction at all 18 fixes, including omitted sites. These are sensitivity calculations, separate from the holdout scores.

| Scenario in the table | Change and result in km³ |
|---|---|
| One named station per run | Leave it out. The range is 65.48 without CB54 to 135.54 without CB116. |
| pair, valley | Exclude CB37–38 together (70.79) or all five Santa María pairs (47.13). |
| far, near, minima, maps | Withhold CB53–55 (26.29), all eight sites inside 27 km (202.63), all three lower limits (174.70) or all eight map-only totals (no supported segmented estimate). Only the far deletion exceeds the factor-two test, at CB54. |
| mapCB…, allMap | Replace one differing logged sum at a time by the labelled mark. The most influential is CB53 at 8 cm (49.66). All five substitutions together give 52.00. |
| logsUp, logsDown, onset, double | Move each logged thickness up or down 1 cm per bed (106.24, 84.72), allow an extra 5 cm at map-only sites (91.73), or double the minima (109.53). These perturbations are hypothetical. |
| swap, NE, SW, vent | Exchange M04/05 thicknesses (99.05), translate all fixes 200 m along each coordinate axis together (97.02–99.47), or move the vent 2 km in each cardinal direction (89.41–95.63). |

Sparse distal coverage and uncertainty over primary preservation dominate. The most useful checks would be the actual field sheet at CB53 and new sections showing undisturbed contacts outside the valley channels.

## Source replay and reuse

On 27 December 2026 the compiler reread the enlarged marks and section boundaries. This was a self-check. Both passes gave the literal labels in the marks table, including the unresolved M07. The basal units at CB116/118 and the discrepancies in the section table above remain interpretation issues. A direct workbook replay corrected a two-line offset in both sheet citations caused by embedded line breaks in a text export. The refit reproduced every grid value and holdout score. The later register correction to the occurrence-only TO - 1 label has no numerical effect.

The public chart redraws measurements. No publisher image is redistributed. FT19 © CSIC, 2019. Follow the article's licence for its artwork. Use authorized copies matching the [checksums](provenance.json) for the following local visual check. Set `PAPER` to the full article, `G` to `NW_Argentina_Holocene_volcanic_ashes-EMP_geochemistry-1_data-glass.xlsx` and `S` to `NW_Argentina_Holocene_volcanic_ashes-particle_size-1_data.xlsx`. The paths in the ledgers are zero-based drawing indices from PyMuPDF 1.26.6. Run from the repository root with Pillow and openpyxl. The two overlays include the original scales and legends. The 49 cards include unmarked crops, contact or symbol positions, readings and decisions. Keep the resulting directory local.

```python
import csv, hashlib, json, os
from pathlib import Path
import fitz
from PIL import Image, ImageDraw
from openpyxl import load_workbook

a = Path("data/audits/cerro-blanco")
o = Path("results/cerro-blanco-plate")
o.mkdir(exist_ok=True, parents=True)
h = json.loads((a/"provenance.json").read_text())["source_sha256"]
def rows(name):
    return list(csv.DictReader((a/name).open(encoding="utf-8")))
def checked(var, key):
    f = Path(os.environ[var])
    assert hashlib.sha256(f.read_bytes()).hexdigest() == h[key]
    return f

for prefix, code in [("G", "8553"), ("S", "8554")]:
    w = load_workbook(checked(prefix, "10.20350/digitalCSIC/"+code+" samples"), data_only=True)
    found = {r["Register"]:r for r in rows("register.csv") if r["Register"][0]==prefix}
    for i, r in enumerate(w["1 Samples"].values, 1):
        if r[12] == "CB2":
            x = found.pop(prefix+str(i))
            assert (str(r[0]), r[1], r[13]) == (x["Sample"], x["IGSN"], x["Unit"])
            assert max(abs(r[2]-float(x["Lat"])), abs(r[3]-float(x["Lon"]))) < 5.1e-8
    assert not found

pdf = fitz.open(checked("PAPER", "10.3989/egeol.43438.515"))
for n, file in [(13, "marks.csv"), (11, "logs.csv")]:
    p = pdf[n-1]
    paths = p.get_drawings()
    def render(box, scale):
        m = p.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=box)
        return Image.frombytes("RGB", (m.width, m.height), m.samples)
    atlas = render(p.rect, 4)
    draw = ImageDraw.Draw(atlas)
    for i, r in enumerate(rows(file)):
        b = paths[int(r["Path"])]["rect"]
        x, y = (b.x0+b.x1)/2, (b.y0+b.y1)/2
        if n == 13:
            assert max(abs(x-float(r["X"])), abs(y-float(r["Y"]))) < .00001
            name, label, radius = r["Mark"], r["Label_m"]+" m", (24, 17)
            tx, ty = (18 if i<12 else 521), 379+24*(i%12)
        else:
            assert abs(b.height-float(r["Height_pt"])) < .006
            assert round(100*b.height/54.31) == int(r["Read_cm"])
            name, label = r["Section"]+"-"+r["Symbol"], r["Read_cm"]+" cm"
            radius = (16, max(19, b.height/2+7))
            tx, ty = (15 if i<13 else 520), 264+20*(i%13)
        box = (x-radius[0], y-radius[1], x+radius[0], y+radius[1])
        im = render(box, 12)
        card = Image.new("RGB", (max(im.width, 505), im.height+50), "white")
        card.paste(im)
        note = ImageDraw.Draw(card)
        note.text((6,im.height+4), f"{name}  p.{n}  ({x:.3f}, {y:.3f}) pt   {label}", fill="black")
        note.text((6,im.height+21), r["Decision"], fill="black")
        card.save(o/(name+".png"))
        draw.line((4*tx+25,4*ty,4*x,4*y), fill="#008679", width=2)
        draw.ellipse((4*x-6,4*y-6,4*x+6,4*y+6), outline="#c50073", width=2)
        draw.text((4*tx,4*ty-6), name, fill="#640044", font_size=18)
    atlas.save(o/f"page-{n}.png")
```

For the public replay run `python -m benchmarks.verify_sources --case cerro-blanco` and `python -m pytest -q tests/test_phases_schema.py -k cerro_blanco`. These check the reported minima, observation atlas, registration, contact scaling and disjoint totals. The source hashes cover the specific copies consulted.
