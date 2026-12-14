# St Vincent in 1902–03 · Historical registration

**No point transfer.** Plate 39 helps distinguish localities, the later chart shows substantial shared geometry, and contemporary accounts describe unstable exposures. None of the fifteen St Vincent candidate reports examined here identifies its measurement position closely enough for a new fixed station. Keep their original values, periods, materials and uncertainty in the [documentary audit](../README.md).

This stage uses **only historical images**. Read the [source guide](../../../sources/soufriere-st-vincent-1902/plate39/README.md) and the [initial](../PLATE39-PROTOCOL.md), [Admiralty](../PLATE39-DATUM.md) and [joined-frame](../PLATE39-SEAMS.md) designs. The latter two are amendments recorded before the relevant comparisons. The joined-frame plan follows discovery of seam discrepancies in the primary model. The local Wallibu and within-plan Waterloo checks are exploratory. No map-based shifts have been applied to the positions below. No field model, gridded land test or inference of ash thickness is used to calibrate either historical map.

## Internal evidence on Plate 39

From the margins of each page, estimate vertical slope `v = dx/dy` and horizontal slope `h = dy/dx`. Regress signed longitude on `x − vy` and north latitude on `y − hx`, each using its own minute ticks. For the two southern pieces retain the respective northern latitude slope and solve the intercept at 15′. Every conversion treats the nominal angles *as if* WGS84 for approximate distances using the ellipsoidal inverse geodesic. This convention does not identify the datum. Stored coordinates and summaries retain calculation precision to allow auditing.

* [Frames](frames.csv) show about 277.10 and 277.79 px/min on the two upper longitude bars, 280.24 and 279.68 below. The upper latitude axes yield 287.48 and 287.13 px/min. At this scale a pixel represents roughly 6.4–6.5 m. Top and bottom spacing differ enough for a visible cumulative drift. [Scale](scale.csv) gives 1,624 m per statute mile across the full four divisions, about 0.91% high. Individual divisions give 1,622–1,629 m. Do not override the angular scale with this bar.
* In [residuals](residuals.csv) the 46 tick records include ties repeated across scans. Absolute residuals for each specified component reach 30.61 m in the primary fit. The 15 water-line checks reach 23.59 m (median 12.76 m). Alternating subsets of each ordered bar (first or second tick, every other tick when at least four available) give maxima of 20.21 and 40.01 m on omitted ticks. The intact, broken-low and broken-high fits separately discard the three damaged picks or use their early/late pixel bounds together. Their residuals always compare with original picks. The Mercator variant replaces latitude by `asinh(tan(latitude))` in radians and inverts this after fitting. The aligned variant sets the frame slopes to zero.
* [Seams](seams.csv) preserve both coordinates in pixels and the second page minus first difference in metres. All 27 legible patches give the same integer offsets, with maximum correlations from 0.872 to 0.998. For the **same printed pixel** the two primary positions differ by 6.37–136.14 m, median 34.61. The separate seam roster retains the blank patch. [Joined coefficients](coefficients.json) are slope, intercept and mean transverse coordinate by margin. Interpolate top/bottom longitude in joined y and left/right latitude in joined x. Average repeated 12′ and 15′ locations first. Coincident pixels then agree by construction. The 15 internal line tests have median 9.50 and maximum 16.44 m. The joined positions of 56 base-page marks differ from primary by 12.70–45.55 m. No fitted map is selected by these results.
* In [coast](coast.csv), primary, joined, aligned, Mercator, alternating and broken-tick variants retain the same 25 west, 25 east and 19 north pixels per scenario. A further 14 north sections have no mainland within the design. Six repeated picks W60–61, E60–61 and N47–48 are projected on the adjacent page too, showing differences of 10.28–31.75 m. Keep them as alternatives. The primary design uses each section **once**. In the aligned version the largest change among these 69 coast picks is 99.14 m, while changing latitude to Mercator alone gives at most 0.59 m. Angular spacings of 15″ correspond to roughly 450–461 m only across a map axis. These sparse intersections do not measure all coastline changes.
* Distinct readings in [the second transcript](../../../sources/soufriere-st-vincent-1902/plate39/director.csv) include x1061 and 579 for the upper 15′ and 10′ labels against 1061.5 and 578 here. The printed 20′ line meets the coast near x1465 and 1164 per that reader. On the regressed transect a few pixels farther south this reading gives 1463 and 1170. At Langley Park the alternative chimney by the larger cluster at x1271 y2159 and the smaller dot x1276 y2164 are only about 46 m apart. A point assignment remains insecure.

[Landmarks](landmarks.csv) include the nominal centre, extrema of the transformed box and greatest corner distance from the representative pick. A coast box covers the measured transect span. For large marks these are dimensions of a printed feature. They do not account for total position error. `same_pixels` retains the full symbol on both projection equations at a seam, extrapolating the box even where the centre itself lies beyond the cropped scan. The lake and crest reach into page 220, producing alternative centres about 63 m from page 221. For the lake the two approximate longitude envelopes are −61.19578 to −61.18646 and −61.19524 to −61.18587, with latitude ranges 13.32480–13.33243 and 13.32467–13.33228. No seam duplicate is a second object.

### Which crater?

The [spans](spans.csv) from the primary chart imply an old rim about 1.53 × 1.37 km, a lake about 1.01 × 0.84 km and a smaller crater about 0.60 × 0.49 km. The estimated smaller centre lies about 0.98 km northeast of the old lake centre. A1 pp.376–78 describes a rim a little under one mile across, shorter north to south, a lake somewhat over half a mile across and a dry smaller crater about one third of a mile across. Its comparisons partly use this very map. The authors identify the **Old Crater** as the principal source and question emission from the new crater attributed to 1812. The lake label gives 1,930 ft above sea level. A lake centre is a geographic reference without the location, size or possible movement of a 1902 vent. A1 pp.354–55 also warns of sketchy interior details, including some river courses and branching.

## Is there common geometry with Admiralty Chart 791?

A791 is a later publication. It shares the longitude reference and credits an 1889 northern survey. Its explicit projection permits a separate affine check. Fit two planes to the chart graticule only, with signed decimal longitude and spherical Mercator north each modelled as `a x + b y + c`. [Coefficients](coefficients.json) list the parameters in that order. The [control table](admiralty_controls.csv) gives a maximum error of 25.36 m on the fitted longitude component and 9.66 m on latitude, with maxima of 27.73 m and 18.08 m on internal check pixels. An extrapolated 13° control farther south is 67.21 m off. The no-skew check reaches 110.98 m on internal check pixels. Neither of these calibrations used a matched object.

The [comparisons](chart_comparison.csv) give A791 **minus** A1 in east and north metres and direct ellipsoidal separation. [Screen](chart_screen.csv) records nine principal matches spanning both coasts including the old lake. Results satisfy the declared geometric criterion for all combinations. They establish neither the exact source edition nor continuity of buildings, piers or shorelines.

|A1 then A791|Median east m|Median north m|Median separation m|Maximum m|
|---|---:|---:|---:|---:|
|Primary, affine|−5.33|−21.93|41.60|118.41|
|Primary, aligned|−15.93|−4.63|53.98|124.22|
|Joined, affine|−1.44|−10.98|54.84|110.27|
|Joined, aligned|−10.84|6.32|60.46|128.36|

In the primary affine comparison dropping both western matches leaves seven (median 29.93 m), dropping the five eastern ones leaves four (68.65 m), omitting the ambiguous north entrance to Chateaubelair Bay leaves eight (35.76 m), adding uncertain Waterloo and Rabaka chimneys gives eleven (52.12 m). Neither one-sided subset can alone test the two-coast criterion. The largest individual difference occurs at Black Point. A791 has no clear matching Georgetown pier and no unambiguous Rabacca pier. It also shows later radio masts at Wallibu and a light at Owia, reinforcing that an inherited chart can contain subsequent changes. The angular offset recommended on A791 is much larger than most pair differences. Test it separately without privileging a satellite fit as historical evidence.

An early scratch run gave a spurious kilometre-scale failure for the aligned chart because an iterator of pairs was exhausted on a second pass. The covariance routine now materializes its input, checks both axis signs and has a regression test against a separate numerical least-squares implementation. This preceded any modern comparisons. The historical data and pre-specified criteria did not change.

## Locality decisions

The [candidate crosswalk](../../../sources/soufriere-st-vincent-1902/plate39/candidates.csv) keeps all fifteen St Vincent leads. [Pairs](pairs.csv) compare actual representative picks, including plausible mistakes. The last column subtracts both far-corner distances from the centre separation. Positive separation on this measure only indicates a gap between those particular printed symbol envelopes. Negative values cannot establish overlap. No distance threshold identifies a site.

* **West.** A1 p.392 distinguishes Richmond Vale House, the next valley south of Richmond Estate, and the headland below Richmond River. A1 p.417 distinguishes Richmond's village below the plantation house from the burned buildings. A2 pp.277 and 281 places Richmond Estate House below the Wallibu plateau and describes a northward spread toward it. The 1869 sale plan independently distinguishes Richmond Estate from Richmond Vale and Golden Grove. The exact house, plantation works and buried village remain unresolved. Do not attach M06 (Richmond Vale) or M32 (burial at Richmond) to the W15 chimney or W12 isolated dot. Likewise W20 at Chateaubelair and W21 a dark mark to its south are about 206 m apart. The M04 village range and M05 roof measurements can overlap. S02 is a later phase. At Rosebank the chimney W23 is about 267 m from W22 on the shore and cannot locate the S05 boat landing. R11 at Morne Ronde is especially dependent on date and exposure, with about 388 m from the printed point W04 to W05 by the village name. W03 at the stream outflow is over 0.5 km from either Larikai cape candidate. R12–14 remain different observation contexts including ravine material.
* **Eastern flank.** The later chart reads Tourama where A1 uses Turema near both a point and an inland group. This supports comparing R03 and R09 by name. Their exact readings, status and observation windows remain in the first audit. E08 headland and E10 possible chimney are 826–829 m apart over the A1 variants. Overland E07 is roughly 292 m from E08 and 870 m from E10. No measurement is located at a particular dot. A1 pp.425, 435 also describes sand accumulation at the coast and thinning toward Overland. A point at a coastal cape would not reproduce the support of that description.
* **Estates.** M20 groups Rabaka, Waterloo and Orange Hill and M23 concerns streams. Distinguish these from individual works. Within the earlier Waterloo plan, the [distance between groups A and B](waterloo.csv) is about 534 m with either page scale estimate (envelope distances about 489–589 m). These groups are houses versus works. Nearby dots beside the Waterloo name on Plate 39 are only about 71 m apart. Do not treat those dots as proof of the two groups' identity. Fields can extend far beyond any mark.
* **Georgetown.** R08's Dickson's Village may correspond to E22, though the isolated mark does not resolve the exposed position. Its centre lies 1,041–1,049 m from Georgetown E25. A possible Mt Bentinck estate mark E24 is about 554 m from E25. Keep the O04 Mount Bentic average and the O05 two-place account apart. The earlier Grand Sable plan shows distinct old and new Georgetown blocks. There is no Experiment Station identification in A1. Do not anchor Hall's R02 measurement at the town blocks or pier. M11 concerns fields near Colonarie, not the individual mark near Colonaire on the small southern strip. O07 and R05 mention Park Hill. Langley Park would be a speculative substitution. M01 and O01 do not have Kingstown controls on this northern sheet.

### A changing shore

A1 pp.417 and 454–56 describes lost settlements at Wallibu and Morne Ronde, a low strip up to perhaps 200 yards across, and changes near the river mouths. Robertson's account places the Wallibu works chimney formerly about 200 yd inland and then near the cliff edge. A1 raises more than one interpretation of coastal loss. A2 pp.280–82 describes a formerly protruding steep fan, a gentler receded shore by 1907, a wandering river, new beach development, and uncertain later slides. Anderson interpreted the main loss as a possible submarine landslide. The observations do not identify a single displacement event or correction for each point.

For scale only, [distance from W09 to a local trace](wallibu.csv) is about 153 m (167 yd). The geometric construction takes the nearest point on straight segments between traced vertices in local east/north metres about W09, using the geodesic inverse to each vertex. The closest primary vertex is near x1272 y1787. The 30 m difference from a nominal 200 yd is under five pixels, comparable to uncertainty in the printed object and foreshore. A reported separation is neither a survey nor an estimate of retreat. Retain the broad western omission test for the later map comparison. Protect accounts of slide, erosion and renewed deposition, with no conversion between shore movement and ash thickness.

## Reproduce

Run from the repository root with the project dependencies. Default verification reconstructs all 13 CSVs and the coefficient file and compares bytes. These files are tables of historical map evidence and checks only. The [script](../../../../benchmarks/st_vincent_1902_plate.py) has no output path into the station registry by default.

```sh
python -m benchmarks.st_vincent_1902_plate
python -m pytest -q tests/test_st_vincent_1902_plate.py
python -m benchmarks.st_vincent_1902_plate --write --output results/plate39/history
```

To audit the upstream copies, collect the exact [source files](../../../sources/soufriere-st-vincent-1902/plate39/upstream.csv) in one local directory outside the checkout. Set `PLATE_ORIGINALS` to this directory and `PLATE_RENDERS` to another local working directory. The following optional example requests the public URLs sequentially and stops on a changed source rather than accepting a substitute. A1 from the earlier audit can be reused under its listed name.

```sh
python - <<'PY'
from hashlib import sha256
from os import environ
from pathlib import Path
from urllib.request import urlopen
from benchmarks.st_vincent_1902_plate import inventory

folder = Path(environ["PLATE_ORIGINALS"])
folder.mkdir(parents=True, exist_ok=True)
for source in inventory():
    path = folder / source["name"]
    n = int(source["bytes"])
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(source["url"], timeout=180) as stream:
            data = stream.read(n+1)
    if len(data) != n or sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(source["name"])
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
PY
python -m benchmarks.st_vincent_1902_plate --originals "$PLATE_ORIGINALS"
```

The optional pixel check uses PyMuPDF 1.26.6 with MuPDF 1.26.11 to render A1, then Pillow and NumPy to verify every render digest, orthogonal frame profile and overlap score. This rendering dependency can be kept separate from the ordinary project installation.

```sh
python - <<'PY'
import os
from pathlib import Path
import fitz

where = Path(os.environ["PLATE_RENDERS"])
where.mkdir(parents=True, exist_ok=True)
with fitz.open(Path(os.environ["PLATE_ORIGINALS"]) / "philtrans07077811.pdf") as doc:
    for page in range(220, 224):
        pix = doc[page-1].get_pixmap(dpi=288, colorspace=fitz.csGRAY, alpha=False)
        pix.save(where / f"p{page}.png")
PY
python -m benchmarks.st_vincent_1902_plate --images "$PLATE_RENDERS"
```

A different renderer can change PNG encoding or pixels and should be audited separately. The optional checks do not automate human interpretation of historical labels. The input ledgers retain the manual readings, ambiguous assignments and absences so disagreement can be examined directly.
