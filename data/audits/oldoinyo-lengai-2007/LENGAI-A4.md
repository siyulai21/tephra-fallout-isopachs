# Resolving field classes on the flanks of Oldoinyo Lengai

[Station ledger](a4-ledger.csv) · [De Schutter marks and source pixels](fieldmarks/README.md) · [Earlier field and GIS search](README.md#checking-the-january-2009-reports-against-the-usgs-field-files) · [Stadlin (2015), ETH thesis 22259](https://doi.org/10.3929/ethz-a-010474108)

## Two northwest pairs, 2 January 2027 UTC

**OL-A4-NW1 adds 4–8 cm. OL-D009 narrows from 0.4–3 to 2–3 cm.** The [ledger](a4-ledger.csv) now contains 26 sites, including 21 cross-map refinements. All coordinates below use the native plates and transforms in [Matching the plates](#matching-the-plates) and the [Fig. 9e registration](fieldmarks/README.md#registration). For private replay use [the ETH copy, PDF pp. 177–178](https://www.research-collection.ethz.ch/bitstreams/e63f8009-3600-4c4b-a780-7b944b1396bc/download#page=177) and the code below. Read the [original Fig. 9e marks 005–014](fieldmarks/cards-1.png) with [the full map](fieldmarks/numbered.png).

The original register, A.1 pp. 150–155, has no log at either mark. We checked the [prior GIS search](README.md#checking-the-january-2009-reports-against-the-usgs-field-files) and searched OpenAlex, DataCite and Crossref for “Oldoinyo Lengai” with “Sherrod” and “tephra thickness map”, “LA07_18” with “Lengai Bosshard-Stadlin” and “Oldonyo Lengai majivu unene Natron 2007”. The survey hits included De Schutter, OFR 2013-1306 and Ootun, already checked. DataCite returned none and Crossref rate-limited the LA07 query. No original site key emerged for these measurements. Both retain the survey's post-eruption local aggregate interpretation, with complete coverage inferred and individual pulses unknown. Survey party, preservation and local variability remain uncertain. Revisit with the investigators' original coordinates or depth sheets.

**NW1 and 007.** On A.4 the green-blue ring at (300.5,125.9) touches the violet ring at (304.1,124.8). Their centres are 3.76 px apart. At row 125, columns 299–304 have rounded Y of 151, 180, 76, 23, 88 and 104. The low values separate two filled interiors. Across the intervening row of the second ring, pixel (304,124) reaches 184. The first centre has peak Y 206, mean 146 and rim 60. Its colour and contrast match the intermediate classes, including nearby 128 (45 mm, peak 189, mean 167) and 133 (45 mm, peak 186, mean 144). As at 016, take the broad 40–80 mm group. The green-blue centre differs from a nearly white low reading. The [oblique check](#the-eight-western-high-readings) projects the two feet to (314.1,133.7) and (318.5,133.1). Separate short features are compatible with the pair around x 314–315 and 319–320. Neither has a long pale column like the high west stations. The crowded relief limits this check. No thickness comes from bar height.

Inverting A.4 gives (35.88577144°, −2.74258146°), 3.68 km from the vent and inside the 14-control hull. The nearest retained stations are OL-D007 at about 105 m, 128 at 203 m and 127 at 230 m. The nearest Fig. 9e mark, 007, projects 4.19 px from NW1 but only 0.49 px from the violet centre. NW1 maps back to Fig. 9e (616.29,426.43), within the roughly five-pixel radius of 007. No second thickness can be read there. Retain 007 as before and use the distinct A.4 ring once.

**008 and 009.** [Fig. 9e](fieldmarks/figure-9.png) gives a yellow foreground circle below 3 cm and an unresolved rim to its west. Their projected centres on A.4 are (285.58,131.56) and (282.69,131.56), respectively. A.4 has separate eastern dark violet and western light interiors at (285.9,131.8) and about (283.7,131.6). The first is 0.39 px from projected 009, 3.22 px from projected 008 and projects back to (606.22,430.56) against the (606.0,430.4) pick. Both A.4 centres lie within the control hull. The intact dark eastern core gives peak Y 73 and mean 49, close to 127 at 30 mm (74 and 53). The pale western core reaches 212. The dark class of 20–30 mm agrees with the strict <3 cm constraint. Retain 3 cm as the rounded endpoint. Preserve the original Fig. 9e position. The old 4 mm survey floor still applies at 051.

The earlier ±1.8 px search around 009 drifted west to the competing ring (283.8,131.6), with similar rim darkness. For the overlap constrain the eastern search to ±1 px. Radii of 0.6, 1.2 and 1.5 px recover the same centre and brightness. A second 9e pick shifted west by 1.14 px, so check the weaker old interval as well as omission of NW1. Retain 008 outside the fit because neither its unmasked central colour nor its individual 9e class is secure.

**Other candidates.** A pale disk at (273.4,152.1) next to 132 lacks a clear match to a low or high key. The southern edge of 127 around (297.4,120.2) might conceal another reading. Both stay unassigned. We revisited the A.4 conflicts at marks 014 and 049 and kept the measured logs. For 141 the printed 53.058′ E gives 1,443 m on the [local Copernicus tile](terrain.json), against GPS 1,634 m. Changing one digit to 53.458′, 53.558′ or 56.058′ gives 1,610, 1,650 or 1,637 m. With latitude held at 02°45.215′ S, their A.4 positions are (323.5,174.4), (330.9,174.4) and (515.3,174.7). None identifies the 9 mm class unambiguously. The latter lies 0.3 px from 142. The same inversion and bilinear heights as above support [continued exclusion](README.md#positions-and-exclusions). No change to the dated records.

## First comparison

**One additional field station and 20 revised bounds** result from comparing two maps of measured deposits. Keep all 24 earlier OL-D stations at their [Fig. 9e positions](fieldmarks/marks.csv). The measurements are repeated across figures, so each contributes once. OL-A4-W1 is a separate western station. At this stage the survey had 172 local sections, 104 measurements, 52 intervals, 14 minima and two ceilings. All 21 affected rows are undifferentiated, with no information about the timing of individual explosions.

## Evidence and coverage

On 29 December 2026 UTC we checked the [ETH copy](https://www.research-collection.ethz.ch/bitstreams/e63f8009-3600-4c4b-a780-7b944b1396bc/download), §§3.3.1 and 3.4.1, pp. 48–51, and all of Appendix A, pp. 147–157. The complete Poppler layout text matched SHA-256 `b1b77988537d9641a5bba9638d620b92d8677d4ec85a96a470f73af37edb3cc0`. Table A.1 supplies the 146 numbered logs already reviewed. Fig. A.4 adds Sherrod measurements. Fig. A.5 shows individual thicknesses as vertical columns on relief. The blue line encloses a vegetation footprint. None of the blue line, shaded relief, vegetation response, interpolated surfaces or regional thickness reports supplies a value.

[De Schutter et al. (2015)](https://doi.org/10.1186/s13617-015-0032-z), pp. 8, 10–12 and Fig. 9e, p. 14, describe the pooled ground survey and 20 points from Sherrod. Stadlin's legend names the layer, but gives no station IDs and no count. Do not infer that every point on this layer was measured by the same party. The maps also include high crater measurements and apparent repeats. The earlier [USGS workbook check](README.md#checking-the-january-2009-reports-against-the-usgs-field-files), [January field account](https://doi.org/10.5479/si.GVP.BGVN200902-222120) and searches for `Thickness_Sherrod`, `2009 Lengai Sherrod ash 17 cm` and `Oldonyo mlipuko majivu unene sentimita Ngaresero Naiyobi` yielded no better site key. Stadlin's LP_18 on p. 126 concerns a 17 cm **clast** in a current deposit. The separately reported 17 cm western ash maximum at about 4 km could apply to more than one site. Do not impose it on any one of these stations.

At the seven older minima, only the open-ended map class required partial status. The second plate supplies a bounded class for the post-eruption local deposit. As for the other closed classes on this survey, infer complete local coverage. Neither map records preserved basal and upper contacts individually. Wind, erosion and downslope transfer remain possible. The study areas include both the early and late falls. No year, observer or explosion is assigned to an individual mark from its location.

## Matching the plates

Use the native images from the ETH PDF with repository cover. No rescaling, sharpening or generated detail enters the readings. The origin is at top left, with x right and y down. The first pixel centre is (0.5, 0.5).

| Printed figure | PDF p. | Native JPEG | SHA-256 |
|---|---:|---:|---|
| 3.2, p. 51 | 72 | 598 × 433 | `1f36b26be381d3f9af79e317ed9989d5dbc16b475eb090d16ac0f571eec2e698` |
| A.4, p. 156 | 177 | 799 × 565 | `04158ff306b842e9c4e5411833cd46df3026730c41a09a88746cc8c525d17c27` |
| A.5, p. 157 | 178 | 952 × 566 | `c341f956eee311f17143b2472eb88a42f3538d3769db6d891ddc310784272d25` |

Use the [earlier A.4 fit and 12 check points](fieldmarks/README.md#positional-corroboration), WGS84 assumed. With E = longitude − 35.91412 and S = −latitude − 2.75973, the A.4 coordinates are

~~~text
x = 426.0160 + 4424.5926 E +    4.9654 S
y = 201.6474 +    5.7532 E + 4407.6231 S
~~~

The ground scale is about 25 m per pixel. The 14 fitted controls had 0.74 pixel RMS and at most 2.30 pixels of residual. The 12 independent checks gave 0.36 pixel RMS and 0.77 maximum. The visual and repeated rim picks in [the ledger](a4-ledger.csv) use this same registration. For 20 matched symbols the RMS between projected 9e and picked A.4 centres is 0.60 pixel, maximum 1.42 at 097. The nearest *other* 9e mark to any of these A.4 centres is 6.6 pixels away, at 097. Symbols on A.4 span about five pixels. The tightest matched western pair, 036 and 037, has separate rims 7.8 pixels apart. Geographic accuracy can be worse than plate-to-plate agreement. 001, 005, 050, 051 and 097 lie outside the A.4 control hull. Only the original 9e positions locate these five in the input.

The maps have different selection and overprinting. Starting in the north and sweeping clockwise, reject the northeast cluster at A.4 (559–574, 112–121) on the [earlier primary-origin concerns](fieldmarks/README.md#which-marks-survived-review), including the third adjacent mark. Around (514,175), mark 049 conflicts with nearby section 142. Leave both the original position decision and the withheld 141 unchanged. In the southeast and southern arc prefer the tabulated profiles wherever they coincide. In the southwest the green symbol at (223.4,377.2) is compatible with the 5–6 cm [Naiyobi report](NAIYOBI.md). Its projected position is about 0.65 km from OL-N and 5.72 km from the village centre. Keep OL-N once given the unresolved bearings and absence of a station label. Keep the west profile, South Crater and the previous crater exclusions. The first comparison withheld the northwest pair at 009. See the [subsequent check](#two-northwest-pairs-2-january-2027-utc). Keep 018 where the A.4 dark marks touch. No distinct match was found at 028 or 039. The 24 earlier measurements therefore yield 20 refinements and four unchanged rows.

## What the colours resolve

The figure keys use millimetres, checked against Fig. 3.2, Table A.1 and the co-located upper and lower flank controls. A.4 separates SB minimum thickness from a Sherrod layer through 100 mm and a further Sherrod layer above that. Both low keys step by 10 mm. The first SB class begins at 4 mm, while the companion key begins at the origin. These map-only decisions precede the [field survey range check](README.md#lower-endpoints-at-two-field-stations), which supplied 4 mm lower endpoints at 009 and 051 before the northwest review. Treat boundaries separated by a final decimal place as closed at printed millimetre resolution. The [original 9e class](fieldmarks/marks.csv) determines which set of keys can apply.

| OL-D IDs unless specified | Fig. 9e | Fig. A.4 interpretation | Accepted cm |
|---|---|---|---:|
| 051 | <3 | Pale first class. The blue outline runs past the rim. | ≤1 |
| 005, 007 | <3 | Intermediate light violet, 10–20 mm | 1–2 |
| 025 | <3 | Dark violet, 20–30 mm | 2–3 |
| 029 | 3–10 | Dark blue, 30–40 mm. Retain the shared 30 mm endpoint. | 3–4 |
| 001, 016, 030, 050, 076, 084, 097 | 3–10 | Green, turquoise or yellow. Combine all four bands spanning 40–80 mm. | 4–8 |
| 017 | 3–10 | Brown, combine the two darkest warm bands spanning 80–100 mm. | 8–10 |
| 015, 033–038 and OL-A4-W1 | >10 except W1 | Pale classes of the high key, rounded outward. See the column check below. | 11.7–34 |

The colours of tiny JPEG symbols change with adjacent ground. We read the enlarged originals, then checked the native centres against the key and known logs. This is a self-check. Use Y = 0.299 R + 0.587 G + 0.114 B. The disk inside radius 1.18 pixels supplies peak and mean Y. Do not map brightness continuously to thickness.

For a control test, start with accepted numbered sections with projected x ≤640 and y ≥10. Omit centres within 4.75 pixels of another retained numbered or OL-D centre, W1 or the position of 109. Require a dark rim (weighted Y ≤100) within 1.5 pixels. Reject the discordant 142. Compare to the minimum measured thickness in A.1, with each interval's low end and no soil addition. This checks the printed palette against 71 isolated marks. Peak Y ranges below are rounded. The 20–30 and 30–40 bands overlap. The independent Fig. 9e classes distinguish the two, and any ambiguity at exactly 30 mm leaves that endpoint available.

| A.1 minimum in mm, inclusive at right | 1–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–70 | 70–80 | 80–90 | 90–100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Controls | 4 | 19 | 16 | 9 | 13 | 2 | 1 | 1 | 3 | 3 |
| Peak Y | 250–252 | 149–185 | 64–98 | 97–119 | 185–219 | 164–172 | 202 | 204 | 129–139 | 41–43 |

The 10–20 mm picks give 162 and 184, the 20–30 mm pick 90, and the 30–40 mm pick 95 with mean 84. The 30–40 legend centres peak at 103 and 123. At 017 the peak of 140 with mean 104 agrees closely with the three 80–90 mm controls (mean 102–109). Preserve the wider 80–100 mm bracket. The seven intermediate stations peak at 166–221 with means of 150–177. The grouped brackets allow for variation between the two keys and masks. The evidence does not warrant one-centimetre bins throughout.

## The eight western high readings

The upper key's first eight light swatches run from a lower edge just above 117 mm through 120, 140, 160, 180, 190, 210, 240 and 340 mm. Use 117 mm as an outward lower endpoint because the fraction is difficult to read. The next six swatches are darker. Use the individual swatches for the endpoints, as the GIS layer name is abbreviated. The full high key reaches about 844 mm. Across the eight field marks the mean Y is 151–223 and the peak 170–250. The first eight swatches give mean 134–208 and peak 197–253. The last six give mean 23–117 and peak 48–157. For the swatches, start x at 687.85 and y at 325.5 + 11.39 j for j = 0…13 and run the same rim check. Small differences in compression and relief make individual high bins uncertain. Even 038, the faintest of the eight field symbols, is substantially lighter on mean Y than the darker group.

[Fig. A.5](https://www.research-collection.ethz.ch/bitstreams/e63f8009-3600-4c4b-a780-7b944b1396bc/download#page=178) exaggerates thickness by a factor of ten. Use it to distinguish groups only. At the projected western sites the long light bars span about 11–24 pixels. At the independently measured 51 cm west profile the bar near x=417 spans about 53 pixels. The paired 035 and 036 columns partly overlap. Their individual lengths remain unresolved. No height is converted to a measurement. A more cautious test would restore the old classes and omit W1, or widen the high union to include the entire darker group as well.

**W1** is a review ID. Inverting the A.4 equations at (273.8,192.4) gives (35.87972004°, −2.75767685°). This is inside the control hull, 3.83 km from the vent, 337 m from 033 and 493 m from 68. The other pale point at (272.1,205.6) is 033. The 13.3 pixel separation exceeds two symbol diameters. Only the latter appears at this position on Fig. 9e. The two positions also have **separate tall light columns** in Fig. A.5. This check matters because the very lowest class in A.4 could otherwise look nearly white. The thin-bed interpretation of W1 is inconsistent with a roughly 12 pixel column like those at the other high western marks. Keep the joint broad class once. The identity with any particular field party remains uncertain.

We tested the view by projecting the base positions into the oblique A.5 plane, leaving all eight western stations out of calibration. The fitted and observed positions below are pixels. The prediction uses A.4 picks and the local height, never the thickness.

| Mark | A.5 predicted foot | Observed column near |
|---|---|---|
| 015 | 289.0,148.4 | 288,148 |
| 033 | 254.7,169.3 | 254,168 |
| W1 | 261.6,163.3 | 261,162 |
| 034 | 296.3,159.0 | 296,160 |
| 035 and 036 | 316.1,155.0 and 317.7,158.5 | 316–318,156–160 |
| 037 | 323.3,159.6 | 322,161 |
| 038 | 340.8,150.0 | 339,150 |

Fit with 13 controls. In order, Table A.1 stations 108, 68, 107, 67, 66, 105, 104, 103, 65, 111 and 110 use their registered positions and A.5 feet (235.8,168), (242.2,171), (236.5,185), (242.5,189), (236.1,202), (245,214), (306,214), (310,232), (310,246), (381.5,133), (404,122). Add 001 from Fig. 9e → (301.5,110) and the separate A.4 southwest point (223.4,377.2) → (98,249). The latter does not require a Naiyobi identification. Bilinearly interpolate Z in metres in the [local relief array](terrain.json) at row (−2.59 − latitude) × 3600 and column (longitude − 35.85) × 3600. For t = (x−400, y−200, (Z−1500)/25, 1), the two A.5 coordinates are (t·u, t·v)/(t·w).

~~~text
u  1.19644330   −0.792436305    0.370323781   421.647479
v −0.0400109615  0.322792037   −1.02382710    164.633314
w −0.00034719847 −0.00154198403 0.000973406194 1
~~~

Start with an affine least-squares fit to t and w=(0,0,0,1). Refit 11 coefficients with SciPy least_squares, soft_l1, scale 1 pixel. The fitted residual is 1.42 pixels RMS and 3.28 maximum. Using only the 11 A.1 controls gives (262.7,163.2) for W1 and (255.2,169.3) for 033, preserving the distinction. Camera parameters, the DEM and the unlabelled view limit this to corroboration.

## Reading and replay

The ETH thesis is in copyright. Only factual station positions, bounds and derived checks accompany this review. For private verification with an authorized ETH copy, use a work directory outside Git. From this audit directory run the commands below with `work` set to that directory. Keep the PDF, extracted images and visual review beside it. The [existing numbered source and cards](fieldmarks/README.md) cover Fig. 9e under a separate CC BY licence.

~~~sh
pdfimages -j -f 177 -l 177 "$work/thesis.pdf" "$work/a4"
pdfimages -j -f 178 -l 178 "$work/thesis.pdf" "$work/a5"
python - "$work" <<'PY'
import csv, hashlib, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

out = Path(sys.argv[1])
p = out / "a4-000.jpg"
assert hashlib.sha256(p.read_bytes()).hexdigest() == "04158ff306b842e9c4e5411833cd46df3026730c41a09a88746cc8c525d17c27"
src = Image.open(p).convert("RGB")
Y = np.array(src) @ np.array([.299,.587,.114])
def read(x, y, reach=1.8):
    xs, ys = [np.arange(round(u*10)/10-reach,round(u*10)/10+reach+.01,.1) for u in (x,y)]
    j,i = np.mgrid[int(y)-6:int(y)+7,int(x)-6:int(x)+7]
    r = np.hypot(i[None,None,:,:]+.5-xs[:,None,None,None],
                 j[None,None,:,:]+.5-ys[None,:,None,None])
    w = np.exp(-.5*((r-1.93)/.33)**2)
    score = (Y[j,i]*w).sum((-1,-2))/w.sum((-1,-2))
    a,b = np.unravel_index(score.argmin(),score.shape)
    core = Y[j,i][r[a,b] < 1.18]
    return xs[a],ys[b],score[a,b],core.max(),core.mean()

def zoom(im, scale):
    return im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST)
src.crop((679,8,790,481)).resize((555,2365),Image.Resampling.NEAREST).save(out/"key.png")
marked = zoom(src,5)
pen = ImageDraw.Draw(marked)
rows = list(csv.DictReader(open("a4-ledger.csv")))
assert len(rows) == 26
for row in rows:
    label = row["ID"]
    x,y = (float(row[c]) for c in (("pred_A4_x","pred_A4_y") if row["pred_A4_x"] else ("pick_x","pick_y")))
    if row["pick_x"]:
        a,b,rim,peak,mean = read(x,y,1.0 if label == 'OL-D009' else 1.8)
        assert np.hypot(a-float(row["pick_x"]),b-float(row["pick_y"]))<.15
        for val,c in [(rim,"rim_Y"),(peak,"peak_Y"),(mean,"mean_Y")]:
            assert abs(val-int(row[c]))<2
        x,y = a,b
    i,j = int(x),int(y)
    patch = src.crop((i-12,j-12,i+13,j+13))
    card = Image.new("RGB",(540,505),"white")
    card.paste(zoom(patch,16),(10,38))
    card.paste(patch,(436,43))
    draw = ImageDraw.Draw(card)
    draw.text((10,12),f"{label}   Fig. A.4   {x:.1f}, {y:.1f}   {row['decision']}",fill="black")
    draw.text((10,458),f"Fig. 9e {row['D9_cm']} cm    Retained {row['retained_cm']} cm    See key.png",fill="black")
    draw.text((10,479),"Original pixels at upper right. Centre in middle pixel of enlarged view.",fill="black")
    card.save(out/f"{label}.png")
    u,v = x*5,y*5
    pen.ellipse((u-15,v-15,u+15,v+15),outline="red",width=2)
    pen.text((u+13,v-24),label.split("-")[-1],fill="black",stroke_width=1,stroke_fill="white")
marked.save(out/"A4-checked.png")
for k,(y0,n) in enumerate([(52.5,10),(189,10),(325.5,14)]):
    print(k,[(round(t[3]),round(t[4])) for t in [read(687.85,y0+11.39*i) for i in range(n)]])
p = out/"a5-000.jpg"
assert hashlib.sha256(p.read_bytes()).hexdigest() == "c341f956eee311f17143b2472eb88a42f3538d3769db6d891ddc310784272d25"
zoom(Image.open(p).crop((222,115,355,184)),8).save(out/"A5-west.png")
zoom(src.crop((260,110,330,170)),12).save(out/"A4-northwest.png")
PY
~~~

The replay picks the darkest rim in a ±1.8 pixel square around each projected position, narrowed to ±1 at 009. The five-pixel diameter, compression and nearby marks limit the colour evidence. A membership change or separate logged depth should be checked against both plates and the earlier tabulated exclusions before changing a bound.

## Sensitivity to the western readings

| Whole-section SPS, unchanged settings | Bulk km³ |
|---|---:|
| Previous 171 stations | 0.02116 |
| All 172 with revised bounds | 0.02338 |
| Drop W1 only | 0.02223 |
| Keep W1 and reinstate all prior classes | 0.02225 |
| Give all eight high symbols the full 11.7–84.4 cm range | 0.02372 |
| Drop W1 and all 20 revised stations | 0.01286 |

The last test removes spatial support as well as class information. Its 45% reduction shows substantial dependence on these sites. Widening the high classes alone changes the estimate by less than 2%. The field gives only 6.59 cm at W1, below the inferred 11.7 cm floor, and 2.97 cm at 051, above its 1 cm ceiling. The southwest and western extrapolation remains poorly controlled. No separate pulse has become mappable.
