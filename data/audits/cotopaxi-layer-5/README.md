# Cotopaxi Layer 5 · Ecuador

**27 whole-bed thicknesses, 6–115 cm.** The target is all primary airfall of the andesitic Plinian eruption that deposited Layer 5. The [paired survey](../cotopaxi/README.md) also covers Layer 3. We leave that eruption separate. This is the first catalogue fit of either bed.

[All readings and joins](marks.csv) · [Terrain controls](controls.csv) · [Source and input hashes](provenance.json) · [Phases](../../inputs/cotopaxi-layer-5-phases.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cotopaxi-layer-5) · [Fit and limitations](../../../eruptions/cotopaxi-layer-5/README.md)

![Numbered 2019 outcrops on modern relief, with the 2011 readings, 2019 transects and the 27 accepted values. Number 1 has no thickness.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/cotopaxi-layer-5/stations.png)

## What belongs to this eruption?

[Biass and Bonadonna (2011), p. 74](https://doi.org/10.1007/s00445-010-0404-5) identify the black scoriaceous lapilli rich in grey lava lithics as the fall of Layer 5 in [Barberi et al. (1995)](https://doi.org/10.1016/0377-0273%2895%2900017-8). Their nominal 1180 ± 80 yr BP is approximate. [Pistolesi et al. (2021)](https://doi.org/10.1029/2021GC009991), [accepted manuscript](https://hdl.handle.net/2158/1247782) lines 162–175, place the eruption slightly **after** 1180 yr BP. They describe one Plinian fall and distinguish the younger Layer 3 pumice (~820 ± 80 yr BP), its own lithic-rich upper bed, Layers 2 and 1, and 1877. No second separately attributable airfall phase emerged for Layer 5.

Use one L5 row per physical outcrop. The mapped readings and both transects describe the thickness of the deposit. The clast selections were for size statistics. They do not delimit the sampled bed thickness. Include lithics deposited with the scoria. Exclude other eruptions, density currents, remobilized sediment, lahars and soils. No cover, erosion cut, missing subunit, one-sided sign or clipped section is identified for any accepted depth in the survey record. On that basis we judge **27 complete, 0 partial** locally. This is an inference from the field authors' treatment of the whole bed, without proof of intact contacts at every site. Unrecognized erosion and compaction can depress the readings. No station-specific measurement errors were supplied.

## Recovery and reconciliation · 26 December 2026 UTC

1. [2011 Fig. 2B](https://link.springer.com/article/10.1007/s00445-010-0404-5/figures/2), p. 75, has 25 solid markers with upright centimetre labels. The large italic curve labels are excluded. The [Fig. 3B survivor panel](https://link.springer.com/article/10.1007/s00445-010-0404-5/figures/3) supplies the corresponding CP codes. CP010 is the starred sample. Appendix 2 Table 9B gives largest lithic sizes, including unfilled cells. None is a deposit thickness. Its CP017 conflicts with plotted CP016 at 19 cm. Retain the plotted name for this single physical mark, even if the name ultimately changes. CP017 has no separate locatable fall reading. Test omission of CP016.
2. I read the map labels again from the rendered original as a self-check. All 25 agree with the [earlier transcription](../cotopaxi/marks.csv) from a different PDF edition. At CP001 the [paired audit](../cotopaxi/README.md#evidence-search-on-19-december-2026-utc) records **27.5 cm** in [Tsunematsu (2012), Fig. 2.1, p. 19](https://doi.org/10.13097/archive-ouverte/unige:26675) and [Tsunematsu and Bonadonna (2015), Fig. 1](https://doi.org/10.1007/s00445-015-0949-4), consistent with the 28 cm map label. Adopt its finer reading once. The Geneva, RERO and Springer files returned 503 on this revisit. We rely on the earlier reading for that half centimetre and test the map value separately.
3. [Biass, Bonadonna and Houghton (2019)](https://doi.org/10.1186/s13617-018-0081-1), [Fig. 1a](https://link.springer.com/article/10.1186/s13617-018-0081-1/figures/1) and [Table 2](https://link.springer.com/article/10.1186/s13617-018-0081-1/tables/2), pp. 4–5, give 28 marks and twelve **outcrop** readings. Their [worked example](https://github.com/e5k/TephraFits/blob/a610b5ed6a36da6ae75e187a7e32b701cb3ea760/demo.m#L33-L39) confirms the arrays. Transcribe only the downwind (DW) and crosswind (XW) pairs in km and cm. Reject area, isopleth and derived isomass columns and Fig. 1b clast data. The authors explicitly note the lack of proximal data downwind.
4. Match the panels by geometry first. Six red and four white points coincide with the earlier map and repeat its thickness exactly. Each value is unique **within** its transect. The only unused DW and XW rows go to the only remaining red and white marks respectively. Their distances independently agree with the summit radii to 0.082 km. Use table precision at all twelve. The other fifteen quantities comprise fourteen map readings and the CP001 section. No readings are summed.

| Marks in the [2019 index](../cotopaxi/transect-marks.csv) | Interpretation | Treatment |
|---|---|---|
| 2–16, black | Earlier outcrops outside these transects | Count each once |
| 17–22, red | CP018, CP019, CP006, CP005, CP010, CP002 | Six repeats |
| 23, red | DW13, 13.1 km, 35 cm | Separate section, 6.80 pt to nearest earlier L5 mark |
| 24–26 and 28, white | CP024, CP027, CP021, CP026 | Four repeats |
| 27, white | XW53, 5.3 km, 33 cm | Separate section, 5.62 pt to nearest earlier L5 mark |
| 1, black | U01 beside the dashed 5 cm line, 21.89 km WNW | No depth or threshold. Keep off the fitting table |

DW13 is near **Layer 3** CP029, but that marker lies about 530 m away and the name is unverified. Test that position without imposing the name. The older CP008 is about 1.47 km from U01. Retain neither proposed cross-eruption alias. A change in code alone cannot move a field symbol or create a second observation. The [earlier 19 December audit](../cotopaxi/README.md) left both eruptions on hold. For L5 we now have a second complete transcription, new independent relief registration, an observatory summit check, local replay for both papers and tests of the disputed joins. Keep name and location qualifications until the CP register emerges.

## Wider search

| Search path and representative terms | Result and remaining leads |
|---|---|
| OpenAlex, Crossref, DataCite, original articles and supplementary references, author repositories, TephraFits and paper library. “Cotopaxi Layer 5 thickness field database downwind transect deposits”, “CP017 CP016”, “1180 BP”, “Biass volcanic hazard Cotopaxi Ecuador masters thesis”, “carotte sédimentaire Colombie Equateur téphras Cotopaxi éruptions scories”. | The 2021 data statement (lines 808–810) points back to earlier studies. Its Fig. 1 and the [hazard products](https://doi.org/10.6084/m9.figshare.14665080) yielded no additional station measurements. [Pisa](https://arpi.unipi.it/handle/11568/26035) yielded no original register. The [earlier table search](../cotopaxi/README.md) also found no unique crosswalk to X or L cycles in Hall and Mothes. Seek the original Biass field sheet or MSc annex for CP017, the unnamed outcrops, precise coordinates and contact states. |
| UCE, IG-EPN and indexed Ecuadorian literature. “Cotopaxi Capa 5 Barberi escoria caída lapilli espesor tefra volcán 1180”, “depósitos de tefra Ambato Machachi Latacunga tefroestratigrafía Cotopaxi perforaciones”, “Latacunga Mulaló ceniza erupción escoria Cotopaxi capas lapilli tefra”. | Maji Dizuela's [Plaza Municipal Sucre excavation, Pujilí](https://www.dspace.uce.edu.ec/bitstreams/ce2d8666-e675-41f9-af31-fe3ace2c190c/download), abstract, reports twelve beds including an unusual layer 9. The proposed comparisons involve Quilotoa and Cotopaxi in 1532–1880. No defensible L5 assignment. |
| “Cotopaxi tefra holoceno testigo laguna Limpiopungo turba Cajas ceniza”, “Cotopaxi tephrochronology Ecuador bogs tephra peat core lacustrine Andean late Holocene”. | [Sucus bog, Papallacta](https://doi.org/10.5194/cp-9-307-2013), §3.1 and Table 2, attributes horizons M1–M3 to Guagua Pichincha or Quilotoa. No identified L5 thickness in the lake search. The [páramo record](https://doi.org/10.1177/09596836221101251) manuscript was inaccessible through HAL. Recheck its stratigraphy if available. |
| “tefra marina Ecuador testigos marinos Golfo Guayaquil sedimentos holoceno ceniza”, “marine tephra offshore Ecuador Carnegie Ridge ODP Leg 202”, “marine core Gulf Guayaquil Ecuador tephra Holocene ash GeoB”. | ODP Leg 202 [1239, Table T8](https://www-odp.tamu.edu/publications/202_IR/VOLUME/CHAPTERS/IR202_10.PDF) and [1240, Table T9](https://www-odp.tamu.edu/publications/202_IR/VOLUME/CHAPTERS/IR202_11.PDF) give ash depths in holes A–C, without an L5 tie. Core gaps and NF entries give no usable constraint. No marine record added. |

## Reconstructing positions

All page coordinates are points east and down from the top left of the unrotated page. Use the centre of each filled circular path's bounding box or the CP010 star box. The full [ledger](marks.csv) stores the source positions, both map readings, transect membership, relief coordinates, checks and decisions. The two 2011 panels are on pp. 3 and 5 of the 18-page article PDF (595.276 × 790.866 pt). The 2019 panel is p. 4 of the 16-page [article](https://hdl.handle.net/10356/89204) (595 × 791 pt). The earlier audit's Geneva versions include a cover. Do not mix page numbers.

- Register the key to the thickness plate by one-to-one minimum total distance after an initial 46.7 pt downward translation. Then fit affine maps from the matched centres. From Fig. 3B point (u,v), predict Fig. 2B at (1.00894847u + 0.001701273v − 4.77721702, 0.0006202494u + 1.01028513v + 43.0001314). The 25 discrepancies are 39.5 m RMS, maximum 63.3 m at CP018. The Fig. 2B 5 km bar spans 24.684 pt. A typical 3.53 pt symbol spans 715 m.
- Map 2019 Fig. 1a (u,v) to (1.07370383u + 0.000003209v + 226.813578, 0.000009878u + 1.07370925v − 41.8827106). The 25 repeated centres agree to 0.29 m RMS, maximum 0.51 m. This checks **reuse of the artwork**. The [earlier black-control fit](../cotopaxi/transect-check.csv) independently recovers the same coloured joins. Keep the original 2011 positions for the 25. Transform the three extra marks to that frame.
- No graticule. Use 2011 Fig. 2B relief (xref 55, 377 × 300 pixels). Subtract (362.8746643, 569.7127686) pt and multiply by (377/180.9891052, 300/143.7892456) for pixel-edge coordinates, centres at half steps. CP001 at (479.4105072, 613.7300415) gives (242.7439636, 91.8370621). DW13 starts at (216.718002, 632.424011) in Fig. 1a and reaches (201.2840686, 140.7188046) pixels.
- Match the unlabelled relief background to the [S01 W079 GLO-30 source](terrain.json). On the 1″ WGS84 post grid use rows 1830:3060, columns 740:2250. Gaussian smooth with σ=1.6 posts. For south and east gradients v,u using 30.715 and 30.922 m spacing, synthesize illumination as `((u+v)/2+sqrt(0.5))/sqrt(1+u*u+v*v)`. Use bilinear interpolation. Exclude the four-pixel rim and pixels whose 3×3 minimum grey is ≤75. Partition into 63 × 60 pixel blocks. Fit on even checkerboard parity, reserving the other 15 blocks. Maximize Pearson correlation by translation search ±60 posts in steps of four around (1565,2505), starting at 505 posts per 160 pixels on each axis. Refine all six coefficients with BFGS at strides two then one.
- With X=(x−188)/160 and Y=(y−150)/160, column = 1566.10089815 + 499.5271453X + 1.06253512Y and row = 2519.16561395 − 0.45058106X + 501.4566542Y. Longitude = −79 + column/3600, latitude = −row/3600. CP001 gives −78.5176034°, −0.6490897°. DW13 gives −78.5534687°, −0.6916778°.
- [Local checks](controls.csv) optimize a translation within ±8 posts per axis per block (Powell, start at zero). Fit and reserved correlations are 0.817 and 0.823. Local offsets are 91 m RMS (maximum 223 m in F2) and 99 m RMS (maximum 277 m in F1), respectively. The eastern rim has the largest shifts. B4 and C4 have poor correlation below 0.4. CP024 and CP027 lie beyond the convex hull of the calibration block centres. Both are inside the full block network. Refitting on the reserved blocks moves any mark at most 24 m. Neighbouring filters overlap. The prior Skadi-based positions for 25 named sections differ by 16 m RMS, maximum 31 m. These are registration checks, with shared geographic information.
- Use the [Instituto Geofísico summit](https://www.igepn.edu.ec/cotopaxi) at 0.683° S, 78.436° W as the vent proxy. All twelve WGS84 radii against Table 2 differ by 0.327 km RMS, maximum 0.493 km at CP005. Most westward distances run long and most northward distances short. The [Smithsonian location](https://volcano.si.edu/volcano.cfm?vn=352050) 0.006° farther north gives 0.611 km RMS, maximum 1.075 km. Allow roughly half a kilometre for plotting and source uncertainty, without assigning station error distributions. Decimal places allow replay. The atlas uses [modern Copernicus terrain and credits](terrain.json).

## Check any original mark

Use the [numbered redrawing](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/cotopaxi-layer-5/stations.png) and [ledger](marks.csv) to locate an ID. The journal originals and original-pixel cards stay local. The 2019 paper carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), but its map cites the earlier survey. We reproduce our measurements and relief rendering, without assuming rights over the 2011 artwork. For the [other PDF editions](../cotopaxi/README.md#replay) use the matching page numbers and hashes. The following replay uses PyMuPDF 1.26.6, NumPy and Pillow at the repository root. Set `BB` and `BBH` to local paths for the two PDFs identified in [provenance.json](provenance.json). Each unmarked 576 dpi panel has a numbered counterpart and ID-specific crops beside 3× nearest-neighbour enlargements. Keep these private.

<details>
<summary>Check the two page geometries, generate the reading cards and reconcile every accepted depth</summary>

```python
import csv, hashlib, json, os
from pathlib import Path
import fitz, numpy as np
from PIL import Image, ImageDraw
root = Path('data/audits/cotopaxi-layer-5')
out = Path('results/cotopaxi-layer-5-plates')
out.mkdir(exist_ok=True, parents=True)
hashes = json.loads((root/'provenance.json').read_text())['source_sha256']
read = lambda path: list(csv.DictReader(path.open(encoding='utf-8')))
marks = read(root/'marks.csv')
def point(row, name):
    return [float(row[name + a]) for a in 'XY']
for label, env, doi, page, rect in [
    ('Fig2B','BB','10.1007/s00445-010-0404-5',2,(356,562,550,720)),
    ('Fig3B','BB','10.1007/s00445-010-0404-5',4,(356,512,550,675)),
    ('Fig1a','BBH','10.1186/s13617-018-0081-1',3,(120,560,302,716)),
]:
    path = Path(os.environ[env])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[doi]
    with fitz.open(path) as doc:
        doc[page].get_pixmap(matrix=fitz.Matrix(3,3)).save(out/f'{label}-page.png')
        pix = doc[page].get_pixmap(clip=rect, matrix=fitz.Matrix(8,8))
    raw = Image.frombytes('RGB', (pix.width,pix.height), pix.samples)
    raw.save(out/f'{label}.png')
    copy = raw.copy()
    pen = ImageDraw.Draw(copy)
    for row in marks:
        if not row[label + '_X']:
            continue
        x,y = np.rint((np.array(point(row,label + '_'))-rect[:2])*8).astype(int)
        card = raw.crop((x-140,y-88,x+140,y+88))
        name = label+'-'+row['ID']
        card.save(out/f'{name}.png')
        card.resize((840,528), Image.Resampling.NEAREST).save(out/f'{name}-3x.png')
        pen.ellipse((x-18,y-18,x+18,y+18),outline='#137c98',width=3)
        pen.text((x,y+23),row['Fig1a_ID'],anchor='mt',fill='#14334d',
                 font_size=16,stroke_width=2,stroke_fill='white')
    copy.save(out/f'{label}-index.png')
field = read(Path('data/inputs/cotopaxi-layer-5-reported.csv'))
assert {r['EvidenceID'] for r in field} == {m['ID'] for m in marks if m['Accepted_cm']}
for row in field:
    m = next(m for m in marks if m['ID']==row['EvidenceID'])
    x,y = point(m,'Relief')
    u,v = (np.array([x-188,y-150])/160) @ np.array([
        [499.5271453,-0.45058106],[1.06253512,501.4566542]]) + [1566.10089815,2519.16561395]
    assert abs(-79+u/3600-float(row['Lon'])) < 5.1e-8
    assert abs(-v/3600-float(row['Lat'])) < 5.1e-8
    cm = '27.5' if m['ID']=='CP001' else m['Table_cm'] or m['Map_cm']
    assert cm == row['Thickness'] == m['Accepted_cm']
```

</details>

## Influence of field decisions

We fixed the input and alternatives before viewing model results. [Sensitivity tests](sensitivity.csv) use five formulations on the same stations within each scenario. The test is conditional on the stated survey and its preservation. It does not incorporate registration error into the published statistical bands. The observed radii are 4.40–25.14 km, bearings 213.25–352.91°. The widest unsampled sector is about 220°. The authors report dense vegetation to the east and a common upwind closure (2011, p. 75). Their curves therefore give no independent check there.

- Omit the named IDs together in each listed group, including the closest three, the two new marks, the fan margins and the two farthest stations. Also remove each listed influential section alone. The smallest intersite separation is about 1.1 km, greater than a symbol diameter.
- `map` uses the original rounded 28 cm at CP001. `cp029` moves DW13 alone to (−78.55775, −0.69377). `register` fits the other fifteen relief blocks, replacing the two intercepts and four slopes in column then row order with (1565.61386608, 2519.30591550, 499.32955352, 0.73417997, −0.67105927, 501.50804011). `shift-nw` and `shift-se` move all sites coherently by 500 m along WGS84 bearings 315° and 135°.
- `gvp` uses the Smithsonian summit. `radial` uses (−78.43901141, −0.68621646), the least-squares origin of the twelve distances (0.129 km RMS). This is a diagnostic involving the full survey. The principal vent comes from IG-EPN independently.
- Refit with accelerated numerics. For each scenario compare regional flanks, the crosswind correction of its gap parent, gap thinning itself, transport trend and smooth narrow. Use `sample_field(Median(fit), data, lat, n_angles=32, n_radii=65)` and `within_cells` with 4 and 16 cm. Record each model's change from its own base, the eight compass reaches of 4 cm and median thicknesses at five fixed locations, even under omission. Only the full-resolution principal run supplies publication estimates.

All **115** numerical checks passed. Effects on the contour footprint and on the volume differ. The regional base on this coarse grid is 0.2876 km³.

| Conditional change | Volume change | Spatial effect |
|---|---:|---|
| Omit CP026, CP021 and XW53 | −29.25% | The 4 cm area grows by just 1.4% while predicted thickness at CP026 falls from 67 to 31 cm. |
| Omit CP026 alone | −22.45% | The predicted thickness there falls to 39 cm. Both this omission and the three-site omission lower volume by over 20% in every formulation. The 115 cm reading is confirmed twice in the same survey. |
| Omit CP018 and CP019 | +20.97% | The 4 cm reach due west increases from 36.0 to 44.1 km. Volume increases by 18.1–21.1% across formulations. CP018 at 25.14 km, 6 cm, is both the farthest identified fall and the farthest measured bed reaching 4 cm. |
| Omit CP021, CP024 and CP027 | −4.26% | The 4 cm reach north falls from 13.54 to 7.72 km. |
| Omit disputed CP016 | +10.86% | The 4 cm southwest reach changes by 0.93 km. The 19 cm value and marker remain legible irrespective of code. |
| Omit both extra transect sites | +1.32% | Relocating DW13 to CP029 instead changes volume by just 0.08%. The later map gives the better documented position. |

The alternate relief fit changes volume by +0.06%. Rounding CP001 to 28 cm gives +0.02%. Coherent 500 m shifts give −7.2% to +4.3%, the Smithsonian summit −9.6% and the radius-derived centre +3.0%. The proximal thickness and the thinning rate beyond the last two western sections matter more here than sub-symbol alignment. Seek independent coverage of these sectors and the unsampled east before interpreting a precise volume.

We fixed four geographic groups, two occupied quadrants and the distal group before fitting. All observations of a section reduce to a single row. No train/test coordinate overlaps occur. The [principal packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/cotopaxi-layer-5/results/angular-reach+regional-flanks/README.md) gives the full-resolution estimate and the predictive checks. The geographic replay puts CP026 above its 95% interval (predictive CDF 0.992), with a withheld median near 41 cm versus 115 cm observed. The 95% intervals cover 26/27 geographic, 27/27 quadrant and 7/7 distal targets. These folds reuse the same survey. They cannot validate an unobserved eastern lobe.

The catalogue gives equal weight to populated folds. Hence geographic 95% coverage is **96.4%** by fold and 26/27 by site. The 0.2886 km³ integral lies near the 0.30 ± 0.06 km³ summary in Pistolesi et al. (2021), lines 405–407. That comparison reuses the same survey. About 68.3% of modeled volume lies outside the hull of the stations and 31.1% beyond their maximum radius. The 220.3° gap accounts for 22.8%. These regions overlap. The [three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/cotopaxi-layer-5/results/angular-reach+regional-flanks/deposit.png) uses the standard regional ETOPO background. The [archived observation atlas](https://github.com/siyulai21/tephra-fallout-isopachs/blob/77b2a764fd30985caec8e81ae0f90972f8537639/eruptions/cotopaxi-layer-5/observations/README.md) resolves finer terrain with the local 1″ crop.
