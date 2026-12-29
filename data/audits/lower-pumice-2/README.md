# Lower Pumice 2 at Santorini

The [two Anafi columns](anafi.md) add **six fall beds at two sites**. Prassa contributes 120–140 cm and Metochi 104 cm. The revised 21-site survey includes 27 phase readings. The two columns and PHI alone resolve the three named units. Coverage remains too sparse for separate maps.

[Reported totals](../../inputs/lower-pumice-2-anafi-reported.csv) · [Fitting input](../../inputs/lower-pumice-2-anafi-fitting.csv) · [Receipt](anafi-provenance.json) · [New estimates](../../../eruptions/lower-pumice-2/README.md)

## Earlier 19-site survey

[Case and map review](../../../eruptions/lower-pumice-2/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2) · [Reported](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/lower-pumice-2-reported.csv) · [Fitting](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/lower-pumice-2-fitting.csv) · [Phases](../../inputs/lower-pumice-2-phases.csv)

## Eruption and scope

Lower Pumice 2 (LP2, marine V-1) lies between the 157 ka and roughly 400 ka cases in the catalogue. [Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), Table 2 and §6.3, place the ash at 176.7 ± 0.6 ka in sapropel S6. The [age model](https://archimer.ifremer.fr/doc/00588/70039/68582.xlsx), sheet “Age model KL51”, row 27, interpolates 176,701 years at its 559.5 cm base. Simmons et al. use about 172 ka. Lower Pumice 1 (V-3, about 185.7 ka) and the Kos ash are distinct events. Use the [Santorini reference](https://volcano.si.edu/volcano.cfm?vn=212040) at 25.396°E, 36.404°N as a proxy on the central Kameni line. The ancient vent is unresolved.

[Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), pp. 108–109, §2.a.5 and Figs. 10b and 11, describe a white basal fall over an orange palaeosol, an inversely graded main fall and a generally conformable transition into LP2-B. The palaeosol separates the two Lower Pumice eruptions. [Gertisser et al. (2009)](https://doi.org/10.1016/j.jvolgeores.2009.07.015) and [Simmons et al. (2017)](https://doi.org/10.1016/j.jvolgeores.2017.05.034) distinguish the thin phreatomagmatic precursor A1 and Plinian A2-1, A2-2 and A3. We sought the full primary fall, including A1 where preserved. Exclude the column-collapse currents of B, the massive phreatomagmatic current deposit C, the lithic lag D and any reworked beds. No separately measurable additional fall was identified in those units.

## Which thickness belongs to each section?

The 19 sections have 21 disjoint phase records. The 17 unpartitioned land observations and KL51 count as complete. The three measured beds at PHI belong to one partial section. These judgments describe recovery of the local fall. They do not require the same set of beds to have reached every site.

- **Thera.** [Numbered stations](rim.png) and the [reading ledger](marks.csv) cover every solid dot in the upper middle panel of Druitt Fig. 11. The caption gives centimetres. Take each retained dot as the authors' local aggregate LP2-A measurement (`ALL`). Their stratigraphy brackets the fall between soil and overlying currents at most exposures, and the panel gives a whole-fall thickness without a truncation flag. This is an inference from the survey, with no guarantee of both contacts at every dot. A1 may pinch out or be unresolved. Do not add the precursor a second time. At D03 the 2,580 cm label agrees in scale with the approximately 25 m Cape Katothera description. The latter gives no new station.
- **Phira Quarry.** [Wulf et al., Supplement 1](https://archimer.ifremer.fr/doc/00588/70039/68583.pdf), Table S1-1 and Figs. S1-1 and S1-9, tie samples SAN15-13, -14 and -15 to the same exposure at 36°24′16.77″N, 25°25′42.27″E. Follow the photo labels in panel a where the text reverses the panels. A2-1 is 50 cm above A1, A2-2 is 150 cm and A3 is 12 m beneath B1. Each named bed has a thickness, but the exposed A1 lacks a usable measurement. Hence PHI contributes one **minimum of 1,400 cm** (50 + 150 + 1,200). Fit at the bound and score as an exceedance. Only this section resolves the subunits, so they cannot support independent phase maps.
- **Overlap.** The surveyed quarry projects to (483.30, 368.58) on Fig. 11, 6.4 pixels or about 170 m from D05 (489.5, 367). The offset falls within registration uncertainty. We cannot establish a second independent face. Retain the logged section and withhold D05 (1,720 cm) as an alternative. No inferred 320 cm residual is assigned to A1. There are no separate constituent maps to sum. Neighbouring marks on the same plate stay distinct.
- **Eastern Mediterranean.** Wulf §4.2.1, Fig. 1, Fig. 3b, Table 2 and §6.3 identify KL51-559.5 as the light ash V-1 in S6. Use their explicit 6 cm, retaining the 553–559.5 cm interval as a 6.5 cm sensitivity. Both bed boundaries are reported within the sapropel, with no indicated loss. Treat the full visible ash as complete but phase-undifferentiated. Its composition supports LP2-A without proving that every subunit reached the core. The 529 cm reference in [Kutterolf et al. (2021), Part 1](https://doi.org/10.1029/2021GC010010) points back to Wulf. Follow the original log and age model.
- **Core position.** The [METEOR M40/4 register](https://www.pangaea.de/expeditions/events/M40/4?format=textfile), station 67 on 23 January 1998, gives M40/4_KL51 at 34.80830°N, 27.28770°E in 2,157 m of water. Wulf's 34°48′49.8″N, 27°17′46.2″E lies about 0.99 km away, near the MC525 multicorer (34.8135°N, 27.296°E, 2,158 m). Use the piston-core position once.

## Recovering the rim stations

The paper, field descriptions, subsequent studies and indexed data yielded no numerical station register for Fig. 11. The [controls](controls.csv) use local pixels in a 760 × 745 crop at (845, 265) of the native 2,424 × 3,469 page 15 scan, with origin at the upper left and pixel centres at half integers. Fit [x, y, 1] by least squares to [25 + column/3600, 37 − row/3600] in WGS84 for the ten fit landmarks on Copernicus GLO-30 N36 E025. Distances use 89,580 and 110,970 m per degree. The fit RMS is 96 m, with 196 m RMS at nine unused checks and a maximum of 447 m at an Akrotiri bend. All 18 centres project on land, 108–368 m inside GSHHG, with positive terrain heights. Keep the transform without snapping. Decimal places allow replay and overstate field accuracy.

On a second enlarged read, all labels matched. D05, D06 and D07 are the three close dots in north-to-south order, 1,720, 1,005 and 905 cm. The inclined 60 and dashed 100 and 1,000 lines have no station dots. No thickness came from a contour, blank area or interpolation. The ledger gives both picks, the adopted centres, assignments and terrain checks.

## Search and open leads

On 27 December 2026 we searched bibliographic indexes (Crossref, OpenAIRE, DataCite and rate-limited OpenAlex), library holdings, linked repositories and expedition records. Queries combined Thera, Santorin, Santorini, Lower Pumice II, LP2-A1, V1/V-1 and Anafi/Anaphi with sections, isopachs, thickness, lake, peat, marine core, borehole and station IDs. Additional terms included Κατώτερη κίσσηρη, Σαντορίνη, Ανάφη, πάχος, τέφρα, λίμνη, πυρήνες, γεωτρήσεις and Τενάγη Φιλίππων, Unterer Bimsstein II and Bohrkerne, kül, karot, sondaj, Gölhisar and turba, and tefra, ceneri and carotaggi.

- The first review treated the 5 and 4 cm annotations as clast sizes. The [full columns and site descriptions](anafi.md) distinguish bed thicknesses from the separate clast measurements. Both profiles now enter the survey.
- The [POS513 records](https://doi.org/10.1594/PANGAEA.937486) (159 entries), [Part 2, §6.2](https://doi.org/10.1029/2021GC010011), ODP Site 967 chapter 8 and [Expedition 398 supplementary workbooks](https://doi.org/10.1130/GEOL.S.31093381.v5) yielded no additional verified LP2 thickness. In particular U1593A/B mentions LP1. KL49 reaches only about 87 ka. [LC21](https://doi.org/10.1016/j.quascirev.2015.04.005) did not yield a demonstrated V-1 bed. Neither an S6 age match alone nor an unspecified V-1 occurrence in a regional synthesis identifies a new measured section. We found no other land, lake, bog or marine log with an independently locatable thickness attributable to this fall.

## What the map can support

**The map is too thin along the main dispersal axis.** The anchored segmented exponential gives 1.991 km³ of bulk fallout. It combines 1.129 km³ inside the 38.1 cm anchor with 0.863 km³ in the outer continuation. The seven doubling contours at 16–1,024 cm are nested and each has a single loop. On the three views the lobe extends eastwards, from 3.59 km at 76.5° for 1,024 cm to 56.55 km at 89.5° for 16 cm. The directional pattern is plausible. The support for its scale is weak.

- D03 and D04 give 25.8 and 19.6 m. The map gives 10.6 and 11.7 m. At PHI it gives about 12.5 m, below the 14 m minimum.
- Sampling GSHHG land on Anafi at 0.0005° spacing and 31–38 km from the vent gives 38–49 cm across 13,322 grid locations. The entire range lies below the independent 120–150 cm report. The grid queries are diagnostic only.
- At KL51 (246.4 km), the native Steered Phase Shapes fit gives 3.39 cm and the anchored continuation gives 0.026 cm against 6 cm observed. About 75.8% of mapped volume is outside the station hull, 10.7% nearer than the closest station and 2.3% farther than KL51. These regions overlap. The largest gap between bearings spans 140.8° and contains 2.2% of volume.
- The native median integrates to 19.42 km³. Integrals of the pointwise quartiles are 6.56 and 93.7 km³. They supply no joint interval. The [other thinning laws](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c998c758d1f1bb2876f2b1452c56118117e54d53/eruptions/lower-pumice-2/README.md#how-much-depends-on-the-thinning-law) also differ sharply. Kutterolf Part 2, §6.2, gives a rough 18.7 km³ minimum. Table 1 lists 18.7 for fall and 30.3 for total tephra. The regional evidence and strong sensitivity to distal extrapolation argue against using 1.99 km³ as a precise eruption size.

### Prediction and sensitivity

We froze the evidence, method, nine standard folds and sensitivity choices before fitting. Scores use the native predictor and equal weight per populated fold. Geographic and quadrant tests both cover 16 of 18 measurements, missing D03 and D04 on the high side. Their mean 95% coverage is 87.5% and 75.0%, with measured log losses 1.781 and 2.143. PHI contributes only to one-sided losses of 3.590 and 3.725. The distal test covers five of five at loss 1.904. Its KL51 prediction has median 0.013 cm with a 95% interval extending from nearly zero to 125 cm. Coverage here does little to establish distal accuracy.

The screening runs used the same estimator on a 720 × 193 grid, flagging volume changes over 10% or a factor of two at a check site for inspection. There were 45 runs including the baseline. These perturbations test leverage and never replace the published readings or tune the fit.

| Change to the 19-section survey | Mapped bulk volume (km³) |
|---|---:|
| Omit KL51 | 1.171 |
| Omit D03, D04 or PHI individually | 1.725, 1.734, 1.805 |
| Any other single omission | 1.897–2.109 |
| Drop D01–02, the seven eastern sections D03–09 including PHI, or the four D04–07 including PHI | 1.139, 1.365, 1.268 |
| Drop D13–18 or D10–18 | 2.424, 2.565 |
| Use D05 in place of PHI, then also omit KL51 | 2.064, 1.199 |
| Use D05 alone among D04–07, or swap the mapped D05 and D06 labels in the full D05 alternative | 1.624, 2.044 |
| KL51 at 6.5 cm, at the MC525 position, or both | 2.024, 1.994, 2.026 |
| First digitization, or translate the map picks by 200 m on each axis NE or SW | 1.988, 1.957, 2.053 |
| Swap labels pairwise for D06/07, 10/11, 13/14 or 15/16 | 1.984–1.989 |
| Allow 15 cm more at PHI or every Thera site as a precursor stress test | 1.994, 2.034 |
| Shift the reference vent 1 or 2 km east, then 1 or 2 km west | 1.779, 1.490, 1.885, 1.748 |

Losing KL51 cuts the 8 cm area from about 3,425 to 1,372 km² and the 128 cm area from 173 to 149 km². At a fixed check point 34.5 km due east of the reference vent, removing KL51 cuts the prediction from 44 to 14 cm. Removing the eastern group instead drops that prediction to 9 cm and leaves less than 1 m at D03. Eight perturbations move the KL51 prediction by more than a factor of two. Even its largest value, 0.31 cm without the eastern group, falls far short of the observed 6 cm. Resolving intermediate-distance sites and the ancient vent matters more for the volume than a sub-kilometre change to the marine fix.

## Source replay and rights

[Source and input checksums](provenance.json) identify the files inspected. The public station graphic is a new drawing. For the original numbered overlay and all 18 paired unmarked and marked details, set `PAPER` to an authorized copy of Druitt et al. with the recorded digest. Run this block from the repository root with Poppler, NumPy and Pillow. It writes `marked.png` and `D01.png` through `D18.png` under `results/lower-pumice-2-plate/`. The mark IDs link the crops to the ledger. Keep those images and the original papers local.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/lower-pumice-2")
out = Path("results/lower-pumice-2-plate")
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
    x += 845
    y += 265
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    tx, ty = 1455, 530+(i-2)*29
    if i < 2:
        tx, ty = 1060, 375+42*i
    elif i >= 12:
        tx, ty = 1350-60*(i-12), 918
        if i == 16:
            tx, ty = 1000, 865
        if i == 17:
            tx, ty = 1170, 951
    a,b = int(x)-106, int(y)-90
    crop = im.crop((a,b,a+245,b+287))
    label = r["Mark"]+"  LP2-A  "+r["Read_cm"]+" cm    "+str((x-845,y-265))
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

The island drawing uses GSHHG 2.3.7 by P. Wessel and W. H. F. Smith. Controls and checks contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA.
