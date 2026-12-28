# Cape Thera fallout on Santorini and in the eastern Mediterranean

The [Anafi Basin audit](anafi.md) adds a 39 cm bed at U1592A, bringing the survey to **30 sections**. See the [updated estimates and holdouts](../../../eruptions/cape-thera/README.md). The figures below describe the earlier survey.

## Earlier survey

The Cape Thera eruption fills a gap between Vourvoulos and the 400 ka cases in the previous catalogue. The age **156.9 ± 2.3 ka** comes from sapropel interpolation at KL51, conditional on the ash correlation. The distal assignment, the proportion of fine ash lost and the actual vent remain uncertain.

[Reported constraints](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/cape-thera-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/35f0601b5848a77fc39baaedd4b3903b13a362a7/data/inputs/cape-thera-fitting.csv) · [Phase readings](../../inputs/cape-thera-phases.csv) · [Source digests](provenance.json) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cape-thera) · [Reconstruction](../../../eruptions/cape-thera/README.md)

![Measured pumice at 22 numbered marks and one logged section, in centimetres](rim.png)

## What was measured

The target includes **opening phreatomagmatic ash, the entire CTR-A pumice fall and primary ash settling offshore**. [Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), §2.b.1, p. 112, distinguish an impact-pitted ash below the grey to buff fall. They give only a regional thickness (<20 cm) for that ash. Figure 11 maps pumice. Neither that panel nor the quarry photograph (Fig. 10c) specifies ash thickness at any dot. No section gets an invented ash cap, a zero, or a copy of the regional maximum. The [sensitivity tests](#sensitivity-to-field-decisions) examine the missing component explicitly.

Later CTR-B includes cross-stratified surge or veneer beds up to 7 m and a ponded ignimbrite up to 60 m. Exclude both and all reworked material. A shard matching B chemistry offshore cannot by itself demonstrate either current transport or a separate airfall layer. Retain discrete correlated ash beds without subdividing them. Keep older Lower Pumice 2, intervening M6, younger M7 and Middle Pumice (W-2) separate. Cape **Therma** 1–3 are other eruptions.

| Physical sections | Phase readings | Whole-section decision | Evidence for preservation |
|---|---:|---|---|
| D01–D22 | 22 | 22 partial | Read local CTR-A as a measured pumice bed. Opening ash falls outside the survey target. The first three correlations are uncertain. |
| SAN15-04 | 2 | 1 partial | Two pumice beds at one face, with an unassigned ash-rich horizon below. |
| POS513 28 and 40 | 2 | 1 complete, 1 partial | Internal bed versus an explicit core-catcher minimum. |
| KL51, LC21, TR172-27 | 3 | 3 complete | Infer full local beds from internal discrete layers and reported thickness or paired depths. Correlations are conditional. |
| U1593B | 1 | 1 complete | Two descriptions bracket a single buried bed between ooze intervals. Retain both readings as an interpretive range. |

Thus 30 phase rows give 29 distinct section totals. A complete marine section denotes the inferred local bed. All six have undifferentiated distal scope and ambiguous phase assignment. None verifies a complete sequence of named phases. The 24 reported minima enter the standard fit at their observed floors, with provenance retained. The only interval stays an interval. The scoring code evaluates minima by their exceedance probabilities.

## Santorini field survey

### Registration

[Marks](marks.csv) links both readings of each mark to a station. [Controls](controls.csv) separates ties and checks. We found no accompanying coordinate table in the 1989 article, exposure guide (p. 126) or later compilation. The generalized section in Fig. 8 and sketches of distributions supply no new observation endpoints.

Use the **upper right Cape Thera panel** of Fig. 11, p. 109. On the unrotated 2,424 × 3,469 one-bit image from PDF page 15, crop a 693 × 714 window starting at (1545, 255). Origin is top left, x right and y down, first pixel centre (0.5, 0.5). Units are centimetres. Both readings use the same scan. The sloping 10 belongs to the isopach. No part of it enters the data. Blanks and the other eight panels contribute no readings.

- Follow the two northern leaders to 130 and 128. The detached 120 is the eastern point. The printed bracket and question mark apply to all three. Keep their possible CTR-A correlations visible and test deleting them together.
- Use 85 once at D04. The text's 85 cm near Phira agrees with this mark. At D11–14 the labels flank four dots. On enlargement associate the highest with 45 on the right, the next with 46 on the left, then 40 on the left and the lower right 46. The first pass swapped the top two. The horizontal offsets make this group less certain, so test both adjacent swaps.
- D17 is the 14 below the coast, D18 the 11 above it. The SW 8 at D19 is independent of the 8 on Aspronisi. For D22 the dot merges with the islet outline. The second pick moves to the black inner mark.

There is no published projection or graticule in this panel. Use the same 10 named shoreline controls and 9 independent check features as the [neighbouring panel audit](../vourvoulos/README.md#registration-and-limits), picking each anew on this panel. Pair the water edge with posts of [Copernicus GLO-30 N36 E025](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_E025_00_DEM/Copernicus_DSM_COG_10_N36_00_E025_00_DEM.tif). Regress WGS84 longitude 25 + column/3600 and latitude 37 − row/3600 separately on x, y and a constant by ordinary least squares. Convert residuals at 89,580 and 110,970 m per degree. Radial RMS is 72 m on controls and 221 m on checks. The largest check misses by 479 m near Akrotiri. Treat the locations as approximate to hundreds of metres. An eight-pixel symbol alone spans about 210 m.

All 22 marks fall on positive DEM elevations, 55–170 m at nearest posts. Relative to the generalized GSHHG shoreline, D19 and D22 appear 1 and 18 m seaward. The 1″ raster gives 104 and 55 m elevations respectively. Retain the measured registration without snapping. Modern relief and shores locate the survey and cannot reconstruct the palaeocoast.

The star at 25.39° E, 36.44° N represents a northern caldera reference. Druitt et al. (pp. 112, 122–123) infer a position north of the Kameni Line only if the northern pumice belongs here. There is no surveyed vent. Test positions nearer the line and farther NE.

The station drawing uses GSHHG 2.3.7 by P. Wessel and W. H. F. Smith. Control locations and elevation checks contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA.

### Quarry contacts

[Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), supplement Table S1-1, Fig. S1-1f and Fig. S1-10a, identify SAN15-04 in Phira Quarry at 36°24′39.63″ N, 25°25′51.51″ E. The lower dark grey pumice (04a, 20 cm) and upper beige pumice (04b, 50 cm) occupy the same logged face below CTA-B. Use the suffixes to distinguish **beds within A**. Both share one position and section. Sum them once to a minimum of 70 cm. The ash-rich separator above M6-4 could include the opening ash but the description neither equates the two nor measures it. SAN15-05 at the same coordinates is the 20 cm M6-4 white pumice and belongs outside the total. The suggested precursor relationship for M6 (S1, pp. 12–14) does not erase that boundary.

Projecting the quarry onto Fig. 11 puts it at (448.39, 357.72), 2.28 pixels or 60 m from D04 and 317 m from D05. This is a plausible revisit within a large quarry. The independent surveys describe different thicknesses for the **same** pumice package. Neither ties an individual 1989 face to the later sample. Preserve both records, never add 70 to 85 or 84. Both nearby points and the quarry stay together in every split. Test omission of each, the nearest pair and the full quarry group. There are no separate maps of sequential beds to overlay in this study.

### Inspect the original marks

The [station drawing](rim.png), [point key](marks.csv) and numbered [rim](https://github.com/siyulai21/tephra-fallout-isopachs/blob/abe2a14a01b18dbe673bf39549f150f535e572df/eruptions/cape-thera/observations/detail-02.png) and [northern](https://github.com/siyulai21/tephra-fallout-isopachs/blob/abe2a14a01b18dbe673bf39549f150f535e572df/eruptions/cape-thera/observations/detail-03.png) details show all interpreted dots. With an authorized copy of the 1989 paper, set the environment variable `PAPER` to its path. From the repository root the following produces an annotated original and one crop per mark in the ignored results directory. Keep those images local.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/cape-thera")
out = Path("results/cape-thera-plate")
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
    x += 1545
    y += 255
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    a, b = int(x) - 75, int(y) - 55
    im.crop((a, b, a+220, b+118)).save(out / (r["Mark"] + ".png"))
    tx, ty = 2100, 540 + 26 * (i-3)
    if i < 3:
        tx, ty = 1545 + [220, 267, 352][i], 321
    if 15 <= i <= 20:
        tx, ty = 1545 + [418, 343, 295, 247, 187, 264][i-15], 905
    if i == 21:
        tx, ty = 1624, 728
    draw.ellipse((x-5, y-5, x+5, y+5), outline="red")
    draw.line((x + (6 if tx>x else -6), y, tx, ty), fill="#1577bb")
    draw.text((tx, ty), r["Mark"], fill="#123457", anchor="rm" if tx<x else "lm",
              stroke_width=2, stroke_fill="white")
overlay.save(out / "marked.png")
```

## Marine evidence

Use sample depths below seafloor unless a core section is specified. [Kutterolf et al. Part 1](https://doi.org/10.1029/2021GC010010), Fig. 1 and the CA17 discussion, trace the marine correlations. The dark CA17 glasses overlap Middle Pumice and Cape Therma 3. Compositional spread, colour and relative stratigraphy favour Cape Thera. The cores sample a restricted set of bearings. None measures a named subdivision of the proximal pumice.

### Poseidon

[All deployments](stations.csv) links 159 thickness entries in [Table 3](../../sources/minoan/pangaea_937486.tsv) to the [POS513 register](https://www.pangaea.de/expeditions/events/POS513?format=textfile). Exclude multibeam tracks. Of 57 gravity and three box deployments, 11 lack table rows and 47 record only other units. Neither supplies a zero. Retain the two intersections with CA17.

| Cast and depth | Reading | Checks |
|---|---:|---|
| 28-1, 183–185 cm | 2 cm | Internal bed below dispersed CA16. The much deeper 266–297 cm package has overlapping chemistry but its order excludes this eruption. |
| 40-1, 491–495 cm | >4 cm | The literal leading greater-than and CC (core catcher) take precedence over shorthand in the text. The base is censored. |

The [ages](https://doi.org/10.1594/PANGAEA.937494) agree on the tops. The [glass means](https://doi.org/10.1594/PANGAEA.937662) and [analyses](https://doi.org/10.1594/PANGAEA.937655) are checks on sample identity. Multiple shards at a level are one observation. Table 3 positions differ from the cast fixes by 5.8 and 5.0 m. Use Table 3 consistently. In Part 1 Fig. 1b, 25° and 27° E fall at x = 197.2825 and 428.35959 PDF points, 37° and 36° N at y = 398.52371 and 513.20068 from the top left. Linear interpolation to the nearest green symbol gives offsets of 0.36 and 3.45 km. Point 40 sits right on the southern map edge. Its symbol is displaced north but the longitude, label and two coordinate sources agree. The nearest-symbol field provides a regional check only. In particular, the larger offsets at unrelated casts 34 and 61 cannot locate individual recoveries.

Positions, identifiers and measurements adapted from Kutterolf, Freundt, Druitt, McPhie, Nomikou, Pank, Schindlbeck-Belo, Hansteen and Allen (2021), [Thicknesses and occurrence of tephras in the Aegean and Mediterranean cores from POSEIDON cruise POS513](https://doi.org/10.1594/PANGAEA.937486), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The cast comparisons, short keys, unit assignments and preservation judgments are additions here.

### Other cores

**KL51**. Wulf et al., §4.2.1, §6.4, Table 2 and Figs. 1 and 8a, report 2 mm of fine ash at 498.5 cm about 12 cm above the Kos Plateau Tuff, below W-2 and two separate M7 candidates. Use 0.2 cm. The discrete bed, undisturbed sediments and limited mixing support a complete local deposit. The [Meteor M40/4 register](https://www.pangaea.de/expeditions/events/M40/4?format=textfile) gives 34.80830° N, 27.28770° E and 2,157 m water depth for piston core M40/4_KL51, station 67. Wulf's 34°48′49.8″ N, 27°17′46.2″ E and 2,158 m put it 988 m away, at the MC525 multicorer coordinates. SL67 and KL67 are separate operations. Retain the exact event identifier. KL49 only reaches about 87 ka.

**LC21**. [Satow et al. (2015)](https://doi.org/10.1016/j.quascirev.2015.04.005), Table 2 and Figs. 1, 8 and 9, identify a visible 42 cm bed at 10.770–11.190 m. Sampling the base for chemistry does not reduce that thickness to the sample width. Their slumping warning concerns five deeper layers with different glass. Treat this massive, vesicular Santorini bed as the local ash accumulation. Focusing, mixing and the small analytical sample (nine microprobe analyses, six pure glass trace analyses) remain material concerns. Satow suggested Middle Pumice. Wulf et al., §6.4, tentatively link the bed to KL51-498.5 on the basis of its age (152.6 ± 9.3 ka), composition and position above KPT. Kutterolf et al. repeat that assignment. Count it once and test both exclusion and the possibility of excess sediment. Use [MD81-LC21](https://www.pangaea.de/expeditions/events/MD81?format=textfile), 35.66° N, 26.58° E at 1,522 m. Satow give 35°40′ N, 26°35′ E at the same depth.

**TR172-27**. Kutterolf et al. Part 1, end of the CA17 account, tentatively assign the 305–307 cm **ash layer** by reinterpreting [Hardiman (1999)](https://doi.org/10.1144/GSL.SP.1999.161.01.06). Infer 2 cm from the paired depths within the recovered 331 cm. The full Hardiman log was unavailable for independent contact checks. This is the weakest thickness interpretation. [Trident 172, Table 1, p. 3](https://web.uri.edu/wp-content/uploads/sites/916/TR172.pdf) gives 35°55.2′ N, 26°03.0′ E at 1,200 m. [URI000077](https://doi.org/10.58052/uri000077) and [section 3 archive half](https://doi.org/10.58052/uri000azw) confirm 35.92° N, 26.05° E. Check the regional position in Part 1 Fig. 1a. TR172-26, trigger core TC and section halves supply no additional site. The [Minoan station crosswalk](../Minoan/occurrence-review/karstens-crosswalk.csv) gives a conflicting secondary position for this ship station. No Minoan thickness enters this survey.

**IODP 398 U1593B**. [Site chapter](https://doi.org/10.14379/iodp.proc.398.107.2024), §2.2 and Table T1, give 36°34.4916′ N, 25°24.9000′ E for B. WGS84 UTM 35N gives 358.19 km E, 4048.88 km N, consistent with Fig. F1 NW of Kolumbo. Use this hole, distinct from U1593A/C and adjacent U1590.

- [Metcalfe et al., supplement](https://doi.org/10.1130/GEOL.S.31093381.v5) Table S6 assigns 6H-1W, 130–142 cm to CTh tentatively. Trace-element ratios and order fit better than major elements. S9 U1593B row 36 repeats 0.12 m at 45.50 m. Their primary-bed screen excludes drilling artifacts and checks fresh vitric material and a sharp conformable base.
- S1, U1593B rows 61–63, logs archive-half ash at 138–141 cm (45.58–45.61 m) between ooze with ash pods. S4 includes glass at 139–140 cm. The overlap in this very section and the same contact sequence support a **3–12 cm** interval for the discrete deposit. Use the narrow ash-only log and the broader interpreted bed as alternatives. Pods in ooze supply no additive thickness. The edges could reflect disturbance. Test a floor of 3 cm as well as both endpoints and omission.
- S4 also labels glass at 99–100 cm Cape Thera. The enclosing 96–101 cm bed at 45.16 m is Tephra Series C in the S9 chronology (row 32), above 37 cm of ooze with pods. Keep that conflict outside the sum. No second CTh measurement emerged in the U1590 or U1593 sheets. A seismic package bounded by the reflector supplies no additional fall thickness.

## Search record

On 27 December 2026 UTC, checked Crossref, OpenAlex, DataCite, the paper library, PANGAEA, the URI sample register, IODP 398 chapters, supplements and references. Searches covered Cape Thera, CTA, CTR-A, CTh, CA17, 157 ka, Thera/Santorin, Phira/Fira quarries, Lower Pumice 2 and M6 contacts. Followed the individual core IDs and depths, including TR172/27, LC21 11.190, KL51, U1593B and the POS513 casts. The older monograph and Hardiman chapter were not available here as complete independent station logs. Some repeat bibliographic queries were rate limited.

| Direction or archive | Representative terms and outcome |
|---|---|
| Islands and caldera walls | `Εκρήξεις Σαντορίνης στρωματογραφία ελαφρόπετρα Φηρά ορυχείο Θήρα`, `Santorin éruption Cap Théra matériaux ponceux cendres`, `Santorin Kap Thera Bims Tuff Mächtigkeit`. Checked the field guide, station map, photographs and Wulf S1. LP2 on Anafi and Bronze Age deposits do not extend CTR. |
| North, west and inland | `MIS 6 157 ka Lesvos Tenaghi Philippon Lake Ohrid Adriatic peatbog cryptotephra`, `Τέφρα Σαντορίνη θαλάσσια ιζήματα γεωτρήσεις Τενάγη Φιλίππων λίμνη τύρφη`. No additional primary bed with thickness and a specific CTR correlation emerged. |
| Eastern Aegean, Anatolia, Crete and Levantine Basin | `Ege denizi Santorini kül tabakası göl karot bataklık Gölcük Ege volkanik tüf sondaj`, `Kreta Santorin Aschenlagen Sedimente`, `cendres épaisseur bassin Égée`, `KL51 LC21 156 ka Kutterolf IODP 398`. Traced the six records above. No additional lake, peat, cruise or borehole thickness survived the age and source checks. |

Highest priorities for a revisit are direct logging of the opening ash at Phira, a glass check on the three northern outcrops, contact evidence for LC21 and TR172-27 and independent sites west of the caldera. No thickness comes from contour sampling, a modelled vent thickness, the length of a geochemical sample or an area estimate.

## Sensitivity to field decisions

The standard [Steered Phase Shapes reconstruction](../../../eruptions/cape-thera/results/steered-phase-shapes/README.md) uses all 29 sites. Freeze the input, site groupings, perturbations and partitions before fitting. Repeat the single-field fit on each modified survey, generating fitting points from the modified reported constraints. Use the same 720 directions and 193 radial samples, recompute support and the terminal slope each time and evaluate every original coordinate. The three alternate cruise positions below are exploratory checks. No sensitivity substitutes for the principal survey.

The table reports bulk terminal and direct median-map volumes in km³, maximum radial extent at 2 and 8 cm in km and the fitted median at LC21 in cm, even when omitted. The direct integral retains the whole extrapolated field. Terminal extrapolation starts at the outer retained area rank. Only the land-only run falls back to limited perimeter support.

| Change | Terminal | Direct | 2 cm | 8 cm | LC21 |
|---|---:|---:|---:|---:|---:|
| None | 0.782 | 5.517 | 153 | 58 | 2.02 |
| Drop D01–03 | 0.792 | 5.321 | 153 | 62 | 2.10 |
| Drop D04 and SAN15-04 | 0.806 | 5.695 | 156 | 59 | 2.04 |
| Also drop D05 | 0.821 | 5.771 | 158 | 59 | 2.04 |
| Drop D11–14 | 0.792 | 5.742 | 153 | 59 | 2.00 |
| Drop D16–22 | 0.898 | 6.135 | 153 | 60 | 2.20 |
| Drop P28-1 | 0.645 | 5.861 | 162 | 62 | 2.25 |
| Drop P40-1 | 0.773 | 5.426 | 144 | 53 | 1.82 |
| Drop KL51 | 0.886 | 4.477 | 243 | 63 | 3.15 |
| Drop LC21 | 0.604 | 2.502 | 102 | 46 | 1.09 |
| Drop TR172-27 | 0.838 | 5.900 | 159 | 59 | 2.18 |
| Drop U1593B | 0.818 | 5.189 | 154 | 59 | 2.01 |
| Drop both POS513 casts | 0.560 | 5.558 | 152 | 56 | 2.05 |
| Drop all four non-POS cores | 0.426 | 1.500 | 123 | 47 | 1.60 |
| Also drop D01–03 | 0.325 | 1.345 | 124 | 47 | 1.71 |
| Drop five cores beyond 50 km | 0.226 | 0.682 | 79 | 34 | 0.88 |
| Land only | 0.223 | 0.295 | 56 | 31 | 0.13 |
| Treat LC21 as a 42 cm ceiling | 0.605 | 2.502 | 102 | 46 | 1.09 |
| U1593B at 3 cm or a 3 cm minimum | 0.792 | 5.072 | 150 | 58 | 1.95 |
| U1593B at 12 cm | 0.857 | 5.996 | 154 | 59 | 2.07 |
| Vent at 25.400° E, 36.415° N | 0.726 | 5.489 | 138 | 51 | 1.87 |
| Vent at 25.405° E, 36.450° N | 0.985 | 5.238 | 162 | 68 | 2.17 |
| Add 5 cm to land floors | 0.857 | 5.572 | 152 | 59 | 2.12 |
| Approach 20 cm extra at every land site | 1.032 | 5.809 | 149 | 59 | 2.22 |

The last two tests impose hypothetical spatially uniform opening ash, using 20 cm as an extreme limiting calculation. They quantify the consequence of missing this phase but cannot constrain its footprint. A 42 cm lower limit instead of an exact LC21 reading reproduces the same point fit by construction. Treating it as a ceiling allows substantial secondary accumulation. Without each marine site in turn, local predictions at P28-1, P40-1, KL51, LC21, TR172-27 and U1593B are 3.98, 2.59, 1.37, 1.09, 3.63 and 3.91 cm respectively. Dropping KL51 moves a 2 cm crossing by up to 91 km.

Deleting individual land sites gives terminal volumes of 0.776–0.802 km³ and maximum 2 cm crossing shifts of 3.1 km or less. First-pass locations and labels give 0.780 km³. Swapping D11 with D12 or D13 with D14 changes the 2 cm boundary by less than 70 m. Shifting just the mapped marks by 155 m both east and north or west and south yields 0.765 or 0.798 km³. Doubling the NE shift gives 0.748 km³. Testing the KL51 and LC21 paper coordinates separately and 26.105° E, 35.922° N for TR172-27 gives 0.781, 0.782 and 0.779 km³, with maximum 2 cm shifts under 0.4 km.

## Map review and prediction limits

The displayed outer line encloses 28 of 29 sites and about 14,772 km² at 2 cm. KL51 falls beyond the main frame but appears in [detail 01](https://github.com/siyulai21/tephra-fallout-isopachs/blob/abe2a14a01b18dbe673bf39549f150f535e572df/eruptions/cape-thera/observations/detail-01.png). The 24-site intermediate frame captures the eastward elongation. In the 16-site close-up the Phira points overlap and the northern sites sit inside the thickest displayed line (64 cm). The actual 128 cm level misses D01 and D02. The vent peak near 300 cm is unobserved. The 4 cm contour misses P40-1 and LC21. Only U1593B tests the northern lobe beyond the rim. The 123° sector clockwise from 210° is empty. Its 3.6% share of the direct integral understates the uncertainty at distance. **88.6%** of that integral lies outside the site hull and **68.8%** beyond the most distant observation.

At 4.76 cm the mapped core contributes 0.565 km³. The outer nine of 18 ranks give a 0.217 km³ exponential tail (27.8%) and **0.782 km³** total. Restricting the slope to one doubling gives 0.841 km³. The [thinning alternatives](../../../eruptions/cape-thera/results/steered-phase-shapes/volume-methods/volume-methods.csv) keep the mapped core for each support choice and continue the thickness–√area relation. Require a stable, decreasing area sequence of at least five quarter-octave ranks, with three distinct sites on each side, and the specified share of perimeter inside the survey hull.

| Perimeter rule | Ranks | Outer cm | Segmented exponential | Power law | Weibull |
|---|---:|---:|---:|---:|---:|
| At least 25% | 18 | 4.76 | 0.884 | 14.93 | 0.813 |
| At least 50% | 17 | 5.66 | 0.794 | 16.24 | 0.738 |
| Bracketing only | 19 | 4.00 | 1.009 | 14.49 | 0.930 |

The power law retains a long thin tail. Direct whole-Earth integrals are 1.974, 5.517 and 19.032 km³ for pointwise lower quartile, median and upper quartile. There is **no joint volume interval**. [Kutterolf et al. Part 2](https://doi.org/10.1029/2021GC010011), p. 15 and Fig. 5b, estimate about 4.1 km³ of fall (2.2 km³ dense rock equivalent) and 35,000 km² inside 0.5 cm using overlapping evidence and an estimated proximal metre. Here the median reaches 91,748 km² at that level. The terminal estimate stops using the mapped field much sooner. Neither the literature estimate nor the large integral validates the extrapolated southeast tail.

Replaying the nine [fixed splits](../../../eruptions/cape-thera/results/steered-phase-shapes/partitions.json) gives geographic, quadrant and distal measured log losses of **1.903, 2.375, 2.780**. Corresponding 95% coverage is **83.3%, 83.3%, 75%** with equal weight per populated fold. Each design tests just four exact beds. Pooled by site, three of four are covered every time. Held-out LC21 medians are 0.80, 0.10 and 0.12 cm with upper 97.5th percentiles of 20.57, 5.61 and 24.40 cm. All miss 42 cm. Even in the full fit the local median is only 2.02 cm.

Minimum exceedance losses are 0.775, 1.017 and 1.073 for 24, 24 and 3 withheld floors respectively. The geographic holdout gives the highest northern floor (D01) only about 16% probability of exceedance. The quadrant holdout gives P40-1 about 5%. U1593B interval losses are 1.651, 1.333 and 1.999. Treat the geometry and volume as conditional reconstructions with weak distal prediction.

Run `python -m benchmarks.verify_sources --case cape-thera` and `python -m pytest tests/test_phases_schema.py -k cape_thera` to replay the section arithmetic, fitting conversion, registration and station checks.
