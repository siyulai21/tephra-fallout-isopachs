# Layer a in northern and eastern Iceland

**113 soil profiles extend the 1477 basaltic fall record.** The [symbol ledger](layer-a.csv) links a printed depth, two readings of the reprint, an independent reading of the primary map, a location check and a decision to each numbered mark. [Open the transparent key](layer-a-key.png) or combine it with the [original plate, p. 332](https://link.springer.com/content/pdf/10.1007/978-94-009-8537-7_20.pdf#page=2) as described below. The JB81 numbers are assigned here. They do not refer to the field numbers of any author.

## Why this layer belongs with V1477

[Benjamínsson (1981), pp. 331–332, Fig. 1](https://doi.org/10.1007/978-94-009-8537-7_20) reports 174 soil profiles, including information supplied by Thorarinsson. The study traces the youngest dark basaltic layer above Öræfajökull 1362 in the east and Hekla H1 (1104) farther northeast. It relates the bed to a 1477 report in Eyjafjörður but attributed the eruption to Kverkfjöll. Preserve that historical distinction. [Payet–Clerc et al. (2026), Fig. S.1](https://doi.org/10.1007/s00445-026-01966-w) explicitly map the northeastern Benjamínsson (1982) observations as V1477 alongside Larsen (1984) and the modern survey. Their black circles give the regional tie. The black diamonds and the modern red sites are separate. The older symbols have no published one-to-one crosswalk to S.1. Count no second copy from that figure.

[Annertz, Nilsson & Sigvaldason (1985), NVI 8503, Table I p. 3 and Fig. 1 p. 5](https://jardvis.hi.is/sites/jardvis.hi.is/files/2024-06/NVI_Report_8503_low_text.pdf#page=7) identify layer a with 1477 and reproduce the 1981 map. The reprint checks reading and placement only. The original Icelandic notebooks and an identifier key for all 174 reported profiles remain open leads. A regional correlation cannot verify the glass chemistry at each field site.

## From dots to records

1. Read the reprint twice, the second time in small windows around the marks without the first transcription. Preserve both preliminary strings, including missing decimal points (`15` could mean 1.5), `o` for open and `?` for doubt. A second reader examined the chapter and reprint independently. Revisit disagreements and dense groups on the original. The number column `independent_cm` gives magnitude. The final `label_cm` also records the qualifier. No line or interpolated value supplied a thickness.
2. The legend differentiates filled stations in cm, ringed occurrences without depths and open non-detections without thresholds. Of 183 reviewed marks, 11 are other features, including a numeral near 098 and an apparent mark absent from the original at 174. The remaining 172 possible sites cannot be matched exhaustively to 174 profiles. Keep the IDs stable, including the nine extra checks at 175–183.
3. Withhold 59 possible sites. Six open circles, four ringed occurrences and three unlabelled points give no quantitative limit. For 18 the number-to-dot association is uncertain, including the single 2.4 near 142–143. Ten decimals remain doubtful. The other holds cover 11 possible repeats within 3 km of earlier registered sections, four land or water conflicts and three overlapping symbols at the 2.2 km scale. Keep these out of totals and fits. Never move a dot to shore.
4. Use **112 measured thicknesses** once each, including 10 cm at 062 and 127, 12 cm at 094 and 096 and distinct 4.4 and 6.4 cm at 155 and 156. The profile protocol supports a local total for the undivided layer. Completeness is inferred from the measurement of the named bed. There are no individual contact descriptions to rule out erosion, mixing or local accumulation. At **063** the original shows `>3`, with the number against a line. Keep the 3 cm lower limit and partial coverage. The author gives no cause for the limit. No pulse or missing contact is inferred. There is no independent phase to map here.

## Location accuracy

Use upper-left pixel origin on the clockwise page, x right and y down. Start from visually selected centres. For dark dots, check the local inscribed radius within a 49-pixel window, penalizing displacement from the pick. Accept centring refinements under nine pixels with radius above six pixels, then review by eye, particularly 118. The [coastal control table](coast.csv) specifies the local extrema on the full-resolution GSHHG coast and the associated points on the map. Fit an affine transformation to the eight fit controls in ISN93 / Lambert 1993 (EPSG:3057), converting longitude first. In km the rounded solution is

```text
E = 343.169601 + 0.110457191 x + 0.000076464 y
N = 752.594336 − 0.000661891 x − 0.110422026 y
```

For 001, (2547, 744) gives (624.561, 668.755) km or 16.202833° W, 66.488684° N. The decimals allow replay. Treat positions as approximate on the kilometre scale. Root mean square displacement is 0.638 km in fit and 0.725 km at five withheld features, largest 1.170 km at Kollumúli. The dot spans about 18–20 pixels or 2.0–2.2 km. Control error can grow inland and beyond the control polygon, which excludes 53 of the additions.

For the [second set of picks](nvi-picks.csv), render PDF page 7 of the NVI report at 300 dpi, then crop the 2233 × 3401 page to the half-open box (70, 48, 2020, 1458). Apply the same method with [the reprint controls](nvi-controls.csv), using eight for fit and withholding seven. RMS errors are 0.608 and 0.871 km respectively, maximum withheld 1.798 km. The 113 included positions differ from the original by a median 0.529 km and at most 1.331 km. These are tests of map registration. Both copies share any error in the underlying field locations.

As a cross-check, `near_S1` and `S1_km` give the closest site number and distance to the 146 Benjamínsson entries in [Guichard et al., v1, Table S1](https://assets-eu.researchsquare.com/files/rs-11680314/v1/27084f1fdb47c149a93c69bc.pdf). The median separation for included dots is 1.10 km. Only 105 (11.53 km), 107 (4.16 km) and 117 (4.32 km) exceed 4 km. All three have labelled, distinct marks. No matching identity is assumed and no mass loading is converted to thickness. These supplementary locations supply neither new stations nor replacement coordinates.

## Read the plate locally

The chapter and its artwork remain with the publisher. From the repository root, supply a lawfully held copy of the five-page chapter. The following command creates the unmarked and keyed maps, legend and side-by-side reading cards **outside the repository** using Poppler and Pillow.

```sh
python - /path/to/chapter.pdf /tmp/layer-a <<'PY'
from pathlib import Path
from PIL import Image, ImageDraw
import csv, hashlib, subprocess, sys
pdf, out = map(Path, sys.argv[1:])
assert hashlib.sha256(pdf.read_bytes()).hexdigest() == "19cb446b34f138233cb39e8b43ee95a7efd1964a0f3827906921b93cae1021cf"
out.mkdir(exist_ok=True, parents=True)
a = Path("data/audits/veidivotn-1477")
subprocess.run(["pdftoppm", "-r", "600", "-f", "2", "-l", "2", "-singlefile",
                "-png", pdf, out/"page"], check=True)
plate = Image.open(out/"page.png").transpose(Image.Transpose.ROTATE_270).convert("RGBA")
keyed = Image.alpha_composite(plate, Image.open(a/"layer-a-key.png").convert("RGBA"))
for name, image in [("original", plate), ("index", keyed)]:
    image.convert("RGB").save(out/(name+".png"))
plate.crop((3970, 1370, 5080, 2020)).save(out/"legend.png")
for r in csv.DictReader((a/"layer-a.csv").open()):
    x, y = int(r["x_px"]), int(r["y_px"])
    card = Image.new("RGB", (864, 334), "white")
    for i, im in enumerate([plate, keyed]):
        box = im.crop((x-108, y-75, x+108, y+75))
        card.paste(box.resize((432, 300), Image.Resampling.NEAREST), (432*i, 0))
    ImageDraw.Draw(card).text((8, 307), "   ".join(r[k] for k in
        ["id", "x_px", "y_px", "mark", "label_cm", "decision"]), fill="black")
    card.save(out/(r["id"]+".png"))
PY
```

## Effect on the reconstruction

At the [published settings](../../../eruptions/veidivotn-1477/README.md) 155 of 156 quantitative sections constrain the whole deposit. The discontinuous upper limit at X101 remains in the evidence table. The northeast envelope now has a shorter offshore extension. Maximum 1 cm reach changes from about 511 km at 60° to 393 km at 44° clockwise from north. A smooth reconstruction has limited ability to represent the reported ENE and NNW lobes separately. Total bulk volume moves from 10.641 to 10.247 km³, with the segmented tail falling from 3.678 to 1.819 km³. Benjamínsson's historical estimate of about 2 km³ used a different map extent and integration. It is no calibration target.

Measured log errors fall in the block test (0.783 to 0.470, 21 to 133 observations) and distal test (0.574 to 0.437, 8 to 38). Repeating the comparison at common older stations on the new splits also lowers both scores (15 block predictions, 0.612 to 0.455, and five distal, 0.675 to 0.560). Block violations get worse for lower limits (0.362 to 1.314) and intervals (0.347 to 0.801). Treat the estimates beyond the measured soils and near the eroded proximal sections with caution.

| Diagnostic change to the 113 additions | Single volume (km³) |
|---|---:|
| Use the reprint positions | 10.250 |
| Remove the ten within 5 km of older sections | 10.383 |
| Remove just 063 | 10.257 |
| Remove both 12 cm readings | 10.313 |
| Remove the 53 outside the control polygon | 9.493 |
| Remove the 52 west of 16° W | 9.499 |
| Remove the 61 at or east of 16° W | 12.734 |

The eastern observations constrain the extension most strongly. These omissions test spatial dependence under the same model. They do not give confidence limits.
