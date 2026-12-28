# Vourvoulos pumice and distal ash

The last interglacial is sparsely represented in this catalogue. On Santorini the Vourvoulos fall reaches 1 m at Phira Quarry. Off Crete a discrete 2 mm bed has been linked to the same eruption. That attribution and the unsampled sea between them matter to any estimate of volume.

[Reported observations](../../inputs/vourvoulos-reported.csv) · [Phase assignments](../../inputs/vourvoulos-phases.csv) · [Fitting input](../../inputs/vourvoulos-fitting.csv) · [Source checksums](provenance.json) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#vourvoulos) · [Results](../../../eruptions/vourvoulos/README.md)

## What survives

[Druitt et al. (1989)](https://doi.org/10.1017/S0016756800006270), Table 1, Figs. 6, 8 and 11 and §2.b.3 (p. 112), identify one primary fall in Vourvoulos (V). The buff basal pumice V-A becomes richer in obsidian chips toward the top. Take the full fall including this change. The pink to beige, cross-stratified, lithic-rich V-B surge locally carries accretionary lapilli. Ignimbrite fills depressions and a lithic lag occurs rarely. Exclude all these current deposits. [Wulf et al. (2020), supplement S1](https://archimer.ifremer.fr/doc/00588/70039/68583.pdf), pp. 17–18, confirm this sequence. Neither account identifies a separate primary fall thickness in V-B. Exclude inter-Plinian M8 below V and M9 above it.

| Original records | Use | Basis for local completeness |
|---|---|---|
| 27 station labels in Druitt Fig. 11 | 27 V-A measurements | The survey maps the full local pumice fall. Infer preservation at each of these points as discussed below. |
| Three sample entries in Wulf Table S1-1 | Two V-A measurements | Whole basal pumice at the quarry and steps. One repeat at the quarry. |
| One visible marine horizon with several published descriptions | One undifferentiated ash measurement | Preserved discrete layer with depth contacts in sapropel S5. Correlation remains provisional. |

There are 30 distinct positions and 30 disjoint section records. All are judged complete locally, including the inferred cases. The 29 island rows are `single_phase` with certain assignment. The core has `undifferentiated_distal` scope and unknown phase attribution. No phase overlay, inter-site addition, invented zeros or imputation enters the fit. The reported and fitting files coincide. Completeness concerns the deposit at each site and does not establish geographic coverage.

## Rim survey

![Stations around the islands with identifiers and thicknesses in centimetres](rim.png)

The [mark ledger](marks.csv) records two readings of each symbol and links the panel to the accepted IDs. Both readings used the same scan. The appendix and tables in Druitt give exposures, summaries and compositions but no station table for this panel. The generalized columns in Fig. 8 omit thin units. We found no point register to recover the missing coordinates or thicknesses directly. Fig. 11 (p. 109, central Vourvoulos panel) explicitly gives centimetres. Read the numbers at dots and the five attached leader lines. Ignore the independent 80, 25 and 10 labels along curves, their geometry, blanks and adjacent panels. D numbers belong to this transcription.

- D01–03 run east from Oia. D04 is the isolated 82 cm observation east of the basin. D05–07 descend the inner wall past Phira. Their 78, 56 and 48 cm labels sit beside separate marks.
- At D08–12 the symbols run together along the cliff. Follow each horizontal leader to its elbow, from top to bottom, to read 25, 24, 19, 17 and 13 cm. Use the respective landward starts at the wall. The free 25 west of this group labels a contour. Adjacent fixes here are less certain than the ordering.
- D13–18 continue south to the 4 cm station. D14 has its own 10 beside a dot. D19–24 turn west across Akrotiri. At D24 the small southern label first read as 6. Two closed loops in the native pixels distinguish 8 from the open 6 at D15 and D20.
- D25 is the 8 on Aspronisi. The islet and dot merge at print scale. Use the inner mark on the repeat pass. D26 and D27 are the southern 95 and northern 80 on Therasia.

The authors distinguish the base and changing top of V-A and survey the thickness of that fallout after emplacement. They give no missing-top qualifier at these marks. The steps exposure specifically preserves the darkened upper part below surges (field guide, p. 126). The younger Skaros unconformity north of Phira cuts the regional succession (p. 114). Loss elsewhere is quite possible. We found no evidence identifying a truncated V-A station in the panel. The erosional contacts described for nearby eruptions cannot establish truncation of V. We therefore infer whole local beds in the mapped exposures, with less certainty where the two contacts are undocumented. The five leaders and cliff cluster receive separate omission tests.

### Registration and limits

Use the unrotated 2,424 × 3,469 one-bit image on PDF page 15. Take the 693 × 714 window from (915, 998), origin at upper left, x right, y down, first pixel centre (0.5, 0.5). The panel has no stated projection, datum or graticule. [Controls](controls.csv) pair coastal landmarks with posts of [Copernicus GLO-30 N36 E025](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_E025_00_DEM/Copernicus_DSM_COG_10_N36_00_E025_00_DEM.tif). Identify the water edge from zero versus positive elevation. Use WGS84 longitude 25 + column/3600 and latitude 37 − row/3600.

Fit an affine transformation by unweighted least squares on the ten fit landmarks only. Multiply [x, y, 1] by the following matrix, keeping full precision in the calculation below.

```text
 0.000292000947   -0.000001068734
-0.000004337767   -0.000234978938
25.3047507        36.4955125
```

The D01 repeat at (268.5, 142.5) gives 25.3825348° E, 36.4617411° N. At 89.58 and 110.97 km per degree, pixels span about 26 m and typical dots span 0.2–0.3 km. All picks lie inside the control hull. Fitted landmarks give 59 m RMS, maximum 114 m. Nine unused landmarks give 205 m RMS, maximum 435 m at the Akrotiri bend. Decimal places allow replay only. The full [GSHHG shoreline](../../../src/empirical_isopach/assets/shorelines/README.md) places all island fixes on land, marginally so at D25 (about 3 m). Retain the observed island assignment. Use modern shores for position checks only.

Druitt et al. place the vent north of the Kameni Line (pp. 112, 122–123). No precise centre is marked for V. Adopt **25.39° E, 36.44° N** as a northern basin proxy. The tests below shift it and also try the [GVP reference](https://volcano.si.edu/volcano.cfm?vn=212040). The vent and inferred axis cannot serve as independent tests of the field interpretation.

The station drawing uses GSHHG 2.3.7 by P. Wessel and W. H. F. Smith. Control locations contain modified Copernicus DEM data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA.

### Inspect the original marks

Use an authorized local copy of the [paper](https://doi.org/10.1017/S0016756800006270) matching the checksum. From the repository root, set `PAPER` to its path and run this code with Poppler, Pillow and NumPy. It checks the registration, then writes the full source page, numbered overlay and 27 unmarked close-ups under ignored `results/vourvoulos-plate/`. Use each [ledger](marks.csv) ID as the PNG basename. The scan and crops stay local.

```python
import csv, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

audit = Path("data/audits/vourvoulos")
out = Path("results/vourvoulos-plate")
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
    x += 915
    y += 998
    assert im.getpixel((int(x), int(y))) == (0, 0, 0)
    a, b = int(x) - 75, int(y) - 55
    im.crop((a, b, a+220, b+118)).save(out / (r["Mark"] + ".png"))
    tx = 940 if i >= 18 else 1550
    ty = 998 + [40, 74, 108, 198, 230, 262, 294, 326, 358, 390, 422, 454, 486, 518,
                550, 582, 614, 646, 550, 577, 604, 631, 658, 685, 470, 265, 225][i]
    if i < 3:
        tx = 915 + [218, 289, 356][i]
        ty = 1087
    if 18 <= i <= 23:
        tx = 915 + [377, 340, 268, 225, 172, 301][i - 18]
        ty = 1649
    draw.ellipse((x-5, y-5, x+5, y+5), outline="red")
    draw.line((x + (6 if tx>x else -6), y, tx, ty), fill="#1577bb")
    draw.text((tx, ty), r["Mark"], fill="#123457", anchor="rm" if tx<x else "lm",
              stroke_width=2, stroke_fill="white")
overlay.save(out / "marked.png")
```

## Quarry and steps

Use [Wulf et al. (2020)](https://doi.org/10.1016/j.earscirev.2019.102964), Table S1-1 on supplement pp. 1 and 3. Cross-check against Fig. S1-1f and photographs S1-13a and S1-15. The narrative on p. 17 swaps the suffixes of SAN16-03a and b. Follow the table, mapped sites and photographs for location and identity. Convert the printed degrees, minutes and seconds as geographic positions, assuming WGS84.

| Sample | N | E | Decision |
|---|---|---|---|
| SAN15-02 | 36°24′45.83″ | 25°25′55.78″ | Phira Quarry. Use 1 m of brown basal pumice, or 100 cm. |
| SAN16-03a | 36°24′45.83″ | 25°25′55.78″ | Same coordinates, site, unit and 1 m. Link to SAN15-02 once. |
| SAN16-03b | 36°25′07.60″ | 25°25′47.00″ | Phira Steps. Use 70 cm between M8 and V-B. The adjacent 70 cm yellow ash M8-12 (SAN17-22) belongs to an older event. |

Both entries give full basal fall thicknesses. The sample names identify glass collections within those beds. The steps log, photo and Druitt field guide support preservation beneath V-B. At the quarry infer completeness from the bed description and illustrated exposure. Neither the sample interval nor a second visit defines an extra pulse.

Relative to the quarry, D06 lies 247 m away and D05 lies 285 m away. The steps are 444 m from D05. There is no common section number or unique match, and readings differ. Retain the distinct exposures and check potential oversampling by omitting each nearby mark, both marks, the two logged sites and the entire cluster in turn.

## Aegean core MD81-LC21

The [MD81 station register](https://www.pangaea.de/expeditions/events/MD81?format=textfile) lists LC21 (LC-21), Calypso corer, 17 January 1995, at **35.66000° N, 26.58000° E**, depth 1,522 m. This agrees with the maps in both Satow papers. Satow et al. (2015) give 35°40′ N, 26°35′ E, within 0.8 km. The 2020 paper (§2.2) prints 35°66′ N, 26°58′ E. The first minute field is impossible. The register supports reading these pairs as decimal degrees. Use the registered cast and test the older rounded position.

- [Satow et al. (2015)](https://doi.org/10.1016/j.quascirev.2015.04.005), Fig. 1 and Table 2, give LC21 (9.709) at 9.707–9.709 m, equivalent to the tabulated **0.2 cm**. The text says about 1 mm and Wulf also describes a millimetre. The depth 970.9 cm identifies this same bed.
- [Satow et al. (2020)](https://doi.org/10.3390/quat3010006), Figs. 1, 2, 5 and 6, §4.2.3 and discussion, describe a discrete 2 mm layer in sapropel S5 without upward or downward reworking. Prefer agreement between contacts, table and reinspection. Test the earlier 1 mm reading separately. No evidence requires an erosion minimum. Marine settling, focusing and compaction remain possible.
- Wulf §6.8 and Fig. 8b match the glass to the silicic end member of V-A. Satow et al. (2020) propose the same origin. The correlation is plausible, with other Santorini eruptions incompletely characterized. Retain the visible bed without assigning an individual phase. Use Wulf Table 2's 126,510 ± 2,920 years for the catalogue age. This is a marine age model. Satow et al. (2020), Table 1, bracket it between 121.8 ± 2 and 126.4 ± 2 ka. The small central-age difference falls within these uncertainties.

### Neighbouring records and searches

Searches covered Vourvoulos, Vourvolous, V-A, Thera, Santorini, Phira/Fira, Therasia, LC21-970.9, W-2, Eemian and S5 in field papers, bibliographic records (Crossref, OpenAlex), DataCite, cruise registers and receiving archives. Greek terms included Βουρβούλος, Βουρβούλου, Θήρα, Θηρασία, κίσσηρη, ηφαιστειακή τέφρα, πυρήνες, τύρφη and γεωτρήσεις. Searches also paired the eruption with Ege Denizi, kül tabakası, karot, göl and sondaj in Turkish, pomici, carote and lago di Monticchio in Italian, and French and German terms for cores, lakes and pumice. Some index requests were rate limited. These are limits on the search, never negative thickness observations.

| Record checked | Reason to keep separate |
|---|---|
| LC21-975.5, 993.5 and deeper samples | Mixed shards at 975.5. The deeper rhyolitic peak has a different chemistry and probable Kos source. Sampling windows cannot set a bed thickness. |
| LC21-899.5, 941.5, 957.5, 959.5 and KL51-346.8 | The upper package includes redistributed ash and evidence for a younger event, with a sediment gap above 970.9. Wulf §6.8 links the separate 5 mm KL51 layer to an inter-Plinian event (M9). Exclude the entire overlying package. |
| [ODP 160-967B](https://www.pangaea.de/expeditions/events/Leg160?format=textfile), 2H-1, 129.5 cm | The register gives 34.06830° N, 32.72530° E in 2,555 m. [Site 967, chapter 8](https://www-odp.tamu.edu/publications/160_IR/VOLUME/CHAPTERS/ir160_08.pdf) gives 34°04.094′ N, 32°43.526′ E. The older cryptotephra ties to LC21-993.5. |
| KB28 W-2 | [Zhang et al. (2023)](https://doi.org/10.1016/j.quascirev.2023.108054) question the distinction from Middle Pumice on mean glass composition. The sapropel placement conflicts with a secure V tie. Keep open pending the [original log](https://doi.org/10.1016/0025-3227(85)90165-3), secure S5 alignment and individual shard data. |
| POS513, southern Aegean | No V thickness in the 159 entries of [Table 3](https://doi.org/10.1594/PANGAEA.937486) ([station crosswalk](../upper-scoriae-2/stations.csv)). [Kutterolf et al., part II](https://doi.org/10.1029/2021GC010011) leave V magma mass unresolved. [IODP Expedition 398](https://doi.org/10.14379/iodp.proc.398.101.2024) chapters 101–114, 201 and 203–207 yielded no named V bed. Uncorrelated pumice and mass-flow units in boreholes supply no assigned airfall here. |
| [Tenaghi Philippon peat](https://doi.org/10.1016/j.quascirev.2018.03.011), pp. 27–28 | TP05-32.225 and 32.265 show redistribution. The age of TP05-32.53 is close (126.2 ka) but chemistry differs. Two shards per gram dry weight in a 2 cm sample cannot establish a fall thickness. |
| [Ohrid and Prespa lakes](https://doi.org/10.5194/bg-7-3273-2010), Monticchio, western Anatolia, Cyprus and Levant | No further assignable V bed with a local reading or bound recovered. Age or an Aegean attribution alone cannot separate these sources. |

A full copy of the Vespa inter-Plinian study and some institutional records could not be retrieved in this search. Priority leads are original field notebooks for the close Phira stations and independently fingerprinted marine cores between Thera and LC21. No contour or regional total fills that gap.

## Independent replay of the calculations

Fix the evidence and standard partitions before fitting. Use the registered [Angular Reach with gap and flank thinning](../../../docs/methods/regional-flanks.md), as at `7f28c468`, at its defaults. No test errors entered site selection or tuning. The [published splits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/vourvoulos/results/angular-reach+regional-flanks/partitions.json) list CSV line numbers. No test coordinate occurs in its training set. Repeat the nine fits from the training rows and compare the held densities and central coverage with [folds.csv](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/vourvoulos/results/angular-reach+regional-flanks/folds.csv). This is a computational check on the same evidence.

### Where predictions fail

The geographic test misses four measurements at nominal 95% coverage. In southern Thera, D19, D23 and D24 have withheld medians about 41%, 23% and 28% of their field values. In the other direction the isolated LC21 site sits above the geographic interval. Its withheld median is 0.0010 cm versus 0.2 cm observed. The quadrant and distal medians there are about 0.00049 and 0.0021 cm. Their wide intervals include the core. That coverage does little to substantiate the distal thickness. The quadrant folds contain 1, 20, 7 and 2 measurements. Equal fold weights give even the single station one quarter of the score. The distal test holds out eight sites and buffers the split.

### Sensitivity design

The [screen](sensitivity.csv) compares each alternative with that model's own unmodified 30-site fit. Check the median integral, 4 and 16 cm areas, eight compass reaches at 4 cm and five predictions at **fixed original locations**, including omitted sites. A change in volume over 20%, unsupported shapes and poor withheld prediction were preselected concerns. These are sensitivity tests only. Use the signed full-resolution grid for published volumes.

For each row set rebuild the fitting CSV from the modified reported observations, then refit with accelerated numerics. Sample the median on 32 azimuths and 65 radial nodes with `sample_field`. Use `within_cells` and every fourth `outer_crossings(4.)` value. `regional` is the primary method, `gap` its base, `crosswind` the crosswind correction applied to that base, `trend` the transport fit before any gap adjustment and `smooth` the protected or underlying smooth fit. Inactive corrections can give identical rows. The checks column records the numerical model check, independent of geological plausibility.

- The omissions column gives all removed sections. Compare the quarry and steps, nearby marks, cliff leaders and western and northern groups as clusters as well as individual influential readings.
- `lc-1mm` uses 0.1 cm. `lc-ceiling` treats the whole visible thickness as a ceiling in case part was focused. `old-fix` uses the 2015 rounded coordinates. `d24-6` tests the initial reading.
- `register` refits the affine map on the nine check landmarks, moving all 27 points together. The vent and three tabulated stations stay fixed. `vent-west` and `vent-east` move only the vent by 0.0223° longitude (about 2 km). `gvp` uses 25.396° E, 36.404° N.

### Which assumptions matter

The source area and the single offshore observation dominate the screen. All 110 numerical checks passed. The five calculations share inputs and model components, so agreement across them gives limited independent support.

| Change | Regional integral on the coarse grid (km³) | Change | Interpretation |
|---|---:|---:|---|
| Original 30 stations | 0.413 | — | Reference for these comparisons |
| Omit LC21 | 0.207 | −50% | The eastward 4 cm reach contracts from 31.6 to 16.8 km. |
| Treat LC21 as a ceiling | 0.145 | −65% | The data would permit much faster thinning. |
| Use 1 mm at LC21 | 0.312 | −24% | The reading matters much more than the old position, which changes volume by less than 0.1%. |
| Move the vent to the GVP position | 2.951 | +614% | The 4 cm footprint grows from 1,153 to 15,494 km². The line reaches about 95 km north across unsampled water. This reference lies well south of the proposed source area. |
| Move the northern proxy west or east by 2 km | 0.377 or 0.347 | −9% or −16% | Even within the northern basin the choice affects inferred thinning. |
| Refit map registration | 0.415 | +0.5% | Overall position shifts have little effect on this integral. |

Across the five models removing the core reduces volume by 50–61%. Moving to the GVP reference increases it by 614–824%. Neither result resolves the eruption vent. The source choice follows the field interpretation, fixed before these tests.

Removing the Phira cluster increases the primary estimate by 13%, the five leaders by 12%. Removing the northern or western stations lowers it by 16% or 9.5%. Individual island deletions change it by at most 7.1%. Even so, omitting Aspronisi moves a 4 cm crossing by about 11 km. The D24 alternative lowers volume by 6.8%. These changes are conditional on the remaining readings. Use the field marks and the station index when interpreting mapped gradients.

### Review of the published map

On the [three views](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/vourvoulos/results/angular-reach+regional-flanks/deposit.png) the 4 cm envelope encloses the 29 island records. It reaches 32 km just south of east toward Anafi. Nothing measures its offshore closure. LC21, outside this frame, is visible on the [observation overview](https://github.com/siyulai21/tephra-fallout-isopachs/blob/77b2a764fd30985caec8e81ae0f90972f8537639/eruptions/vourvoulos/observations/overview.png). The 8 cm curve cuts southern Thera too far north at D19, D23 and D24 and encloses four thinner readings. The 16 cm curve includes the 13 cm D12. The 32 cm line separates the 11 thicker readings from the rest. The 64 cm loop encloses D01–03, missing six of the eight thickest sites and including a 55 cm bed. At Phira Quarry the model gives 42 cm for 100 cm measured. This smoothing weakens any inference about the source from the inner loop.

The intermediate view shows all five levels, the proximal view 16, 32 and 64 cm. Contours remain nested with no isolated lobes. The hillshade and coast resolve the islands at regional scale. Close cliff points merge visually, so use the numbered observation plates and field ledger for individual sections. The map's eastward widening is poorly supported. About 38% of the median integral falls in the 89° survey gap between bearings 16° and 105°.

Use **0.414 km³** as a provisional bulk airfall reconstruction. About 87% lies outside the station hull and 23% beyond the most distant observation. The pointwise quartile surfaces integrate to 0.184 and 1.171 km³. They do not give a joint volume interval. The exponential and Weibull continuations give 0.196 and 0.214 km³. The power law assigns 3.451 of 3.584 km³ to its distal tail and diverges on an infinite plane. The difference reflects how little the far field is constrained.

The 193 × 240 grid reproduces direct station medians within 0.00050 log₁₀ cm. Independent integrations used 4,096 points per scramble. The fold replay matched the production scores and splits. The later catalogue update in [#380](https://github.com/siyulai21/tephra-fallout-isopachs/pull/380) changed other eruptions while this fit ran. The primary method, frozen inputs and validation code are unchanged.

## Adjacent Anhydros Ridge holes and the W-2 comparison

The [Pank et al. glass data](https://doi.org/10.14379/iodp.proc.398.206supp.2026) identify a lead between the Upper Scoriae-like suite and the deeper Kos ash at [U1600](https://doi.org/10.14379/iodp.proc.398.114.2024). [Shipboard logs pp. 3 and 16](https://publications.iodp.org/proceedings/398/EXP_REPT/CORES/CORU1600.PDF#page=3) and [Jutzeler et al., Disturbance.xlsx rows 457 and 467](https://doi.org/10.14379/iodp.proc.398.203supp.2025) prevent a reliable assignment.

- U1600A 3H-1, 3–5 and 18–20 cm (S15 rows 549, 558) have normalized mean SiO₂ 66.88 and 67.35 wt%, and FeO 5.38 and 5.28 wt%. Both lie in confirmed mid-core flow-in from 0 to 21 cm. The 21 cm is a disturbed interval. Neither sample supports a local bed width.
- U1600B 3F-2, 108–110 cm (S16 row 828) has 65.40 wt% SiO₂ and 5.88 wt% FeO. The correlative depth is uncertain. The lapilli interval includes more mafic 61–63 cm material (row 809, 58.37 wt% SiO₂). Do not transfer a contact from A to B or ascribe the packet to one event. Kos-like glass at 3F-3, 71–72 cm, row 920 (77.67 wt% SiO₂, 4.45 wt% K₂O, Zr/Nb 2.32), brackets the succession only broadly.
- [Zhang et al. (2023), p. 6](https://doi.org/10.1016/j.quascirev.2023.108054) and [appendix §4 Fig. 5](https://ars.els-cdn.com/content/image/1-s2.0-S0277379123001026-mmc1.docx) show substantial overlap with Middle Pumice and only a mean for KB28 W-2. Their alternative sapropel assignment remains open. [Metcalfe et al. (2025), revised S4](https://ars.els-cdn.com/content/image/1-s2.0-S0012821X25004315-mmc8.zip) assign W-2 to Middle Pumice at U1589A/B and U1592A. The Vourvoulos listing in their supplementary Table S3 supplies an eruption age, not a bed-specific measurement. No independent, intact V horizon emerged from the checks. A dated undisturbed S5 glass profile at U1600 would warrant revisiting the ridge.
