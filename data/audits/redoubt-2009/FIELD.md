# Redoubt field and archive checks

The [source ledger](sources.csv) identifies each edition. For the
[archive index](samples.csv) and decision on admission see the [overview](README.md).
Row numbers here are one-based dBASE records. Short station numbers such as 037
abbreviate `09RDKLW037`. E01–E27 refer to [external observations](external.csv).
The [camera ledger](photographs.csv) links each image to its Alaska Volcano
Observatory (AVO) page and credit.

## Replication and assignment

The [package counts](package-summary.csv) permit a direct audit of DGGS MP 143,
`metadata/MP143.txt`, Attribute Accuracy and Completeness reports. A load is
one nonblank `mpua_gm2` row. A distinct location is one printed NAD83 longitude
and latitude. Distance bands use the [GNIS](geographic-controls.csv) Redoubt
summit 1413853 as a reproducible reference, with no claim to a specific
explosion source. A is ≤30 km, B is >30 and <200, C is 200–300 and D is >300.

| Package | Metadata | Nonblank rows / distinct positions | Reconciliation |
| --- | --- | --- | --- |
| 2–4 | 32 samples | 18 / 16 | Another 14 rows combine 2–4 and 5. This reproduces 32 arithmetically but cannot establish a partition of mass. |
| 5 | 17 samples at 200–300 km and 20 nearer | 37 / 25 | 24 rows at 16 positions in C, one at 301.2 km, 12 at eight positions nearer. Counting C and D by position gives 17. |
| 6 | 19 | 19 / 19 | One loading has a blank finer assignment. The grouped count agrees. |
| 7–8 | 26 | 26 / 26 | Only two of these loads explicitly identify event 8 in `FinalUnit`. |
| 9–18 | 58 | 58 / 49 | Distinct layers, measured repeats and uncertain duplicates all occur. |
| 19 | Seven separate sites within 30 km and ten distal samples on deposition day | 23 / 22 | Seven single-package proximal positions. April 4 has ten distal station IDs but just nine loads. Row 145 has no load. There are seven more loads on April 5. |
| 8 and 19 together | Eight composite locations within 30 km | 10 / 10 | All are within 30 km. The final metadata sentence for event 19 also refers to eight proximal samples. |

These comparisons cannot recover which original measurements controlled a drawn
contour. Source contours combine the samples, MODIS imagery and NEXRAD. They
would give dependent tests of a model trained on these records. NEXRAD also
informed sampling and stratigraphic assignments. The event 7–8 metadata
identifies March 26 road collections across Cook Inlet with event 8. The
March 29 collection dates recorded for rows 56–70 preclude applying that
specific date rule wholesale.

Check the [repeat ledger](repeat-review.csv) before aggregating. Rows 312 and
314 are explicitly paired, yet read 256 and 1,027 g/m². Rows 271 and 273
share a package but identify different explosions. At 039 the bulk sample of
layer 3 (97) is assigned to event 6, whereas the measured layer 3 (101)
belongs to 9–18, and row 99 identifies event 6 without a layer number.
At 040 row 104 may combine two beds. At 074, 206 and 207 both name 11–15
as the finer unit but give `ua` and `2-4, 5` respectively for the package.
Row 399 mentions March 23, 2010 despite collection in May 2009.

Eight Redoubt 2009 geochemical entries in [MP 164](geodiva.csv) yield just
[four MP 143 matches](aliquots.csv) by common AT accession, all within 0.41 m.
For example, 09RDRGM004a–c correspond to 09AGMcRDT004. The MP 164 citation
is 8333 ([Coombs and others](https://doi.org/10.1016/j.jvolgeores.2012.01.002)).
All [24 MP 164 contours](mp164-contours.csv) cite MP 143, citation 7483.
Neither the geochemical aliquots nor reissued linework expands thickness coverage.

## Which sites are the same?

[Distances](distances.csv) use the GRS80 ellipsoid and bearings clockwise
from north. Comparison points from different map sources and dates are used
as published, or converted as indicated in [anchors](anchors.csv). Modest
datum offsets cannot explain the large mismatches below. A locality name
alone cannot pin a sample to an airport, ranger station or survey marker.

* **Hut.** [RI table 4](seismic-table.csv), p. 34, places RDJH 12.23 km
  from the summit. Rows 40 and 79 lie 11 and 50 m from the station, 41 m
  apart. This favors the 12 km captions in images 17002 and 17029 over the
  6 km in 17003. DFR is a separate site. Rows 22, 32 and 398 are within 19 m
  of DFR. Images 16998 and 17033 document sampling there.
* **Station controls.** Compare the 15 eruption-era rows with [AV network
  vertical channels and terrain](station-controls.csv). All 15 numbers
  under the printed feet label are closer to the corresponding 3DEP
  elevations when treated as metres. Eleven exactly match the like-named
  instrument's elevation in metres. The [comparison](control-check.csv) also
  flags the eruption-era RDW position as identical to the AV.RD02 channel
  and 5.87 km from AV.RDW. REF and RDWB have discrepancies of 545 and 99 m.
  The station list includes historical and later deployments. `active`
  indicates the cohort compared, without implying uninterrupted operation.
  The channel query selects blank-location BHZ or EHZ records overlapping
  the episode. USGS 1 arc-second n61w153 values are read at the cell
  containing the printed coordinates, with the range of cell centres within
  250 m for context. Topography from 2014, rough relief, differing elevation
  datums and instrument moves limit the comparison. No station is relocated.
* **Kenai traverse.** Row 69, labeled Soldotna/Sterling, is 47.7 and 63.7 km
  from the respective named points. It falls in a [TIGER/Line Cook Inlet
  polygon](road-check.json), 5.7 km from the Kalgin Island name point and
  42.49 km from the closest segment named Sterling Hwy. The road check
  selects the nearest point in Alaska Albers (EPSG:3338) then reports
  geodesic distance. 2025 map geometry is a gross plausibility test.
  Row 70, labeled Cooper Center, is 1.15 km from Cooper Landing. Neither
  discrepancy selects a unique repair.
* **March 31.** Station 046 says northwest of 045, but lies 35.88 km away
  at 93.25°. Several earlier traverse steps also go north to northeast.
  [Young and others](https://doi.org/10.1002/2014JD021949), table 2 and
  pp. 11390, 11392, report separate 5 mm ash zones under 43 cm snow,
  divided by 5 mm pure snow (E25–26). Field thickness includes incorporated
  snow. A coarser layer was omitted from the albedo study and the basal
  55.5 cm of snow was modeled. The authors acknowledge 2014 information
  from Schaefer and Wallace. The nearest March 31 survey position, 040,
  is 1,560 m away, beyond the 621 m corner distance for rounding to 0.01°.
  A changed or generalized location remains possible. No event or direct
  sample link is established.

## A snow-pit challenge at the Hut

[Times and distances](comparisons.json) preserve several disconfirming checks.
[RI table 2](chronology.csv) uses AKDT, UTC minus eight hours. EXIF
`DateTimeOriginal` is a camera clock with unknown offset. Public dates and
camera dates disagree on 17738 and 19476.

The three Hut readings E01–03 from March 23 give about 5–6 cm. If the
clocks were local, the photographs precede event 6 by 195–214 minutes.
At 002, rows 40–42 sample upper material assigned to event 5 and rows
43–45 span the early sequence. A plausible interpretation of the photographed
depth is cumulative through event 5. On March 31 at nearby 037, the
lowermost measured layer (86) spans the first five explosions. Three higher
layers (83–85) have later assignments. Images 17754–56 refer to the initial
explosions but a visible stack need not all be that old. A red sampling
template on a different plane is unreliable as a vertical scale.

Can a later photograph isolate a comparable depth? AVO [18279](https://avo.alaska.edu/image/view/18279)
and [18280](https://avo.alaska.edu/image/view/18280) document an April 21
pit. The second includes a scale. The [graphical readings](hut-apparent.csv)
give **2.53–3.08 cm projected width** for the lower dark band. Neither
the precise pit nor its correspondence to a sampled layer is known.

![Apparent lower-band widths in AVO photo 18280](hut-profiles.png)

The exact JPEG is 3,872 × 2,592 pixels. Integer coordinates index pixel
centres from zero in the upper left. At row 310, eight transitions in
Pillow grayscale value across 160 give [seven alternating centimetres](hut-scale.csv)
with millimetre ticks, or 164.57 px/cm overall. [Luminance sums](hut-strips.csv)
average columns `x−32` through `x+31` and rows `y−4` through `y+3`
after division by 512. The profile centre is therefore `(x−0.5, y−0.5)`.
A centred five-block mean suppresses individual grains. Use the brightest
separator in rows 1510–1720, median band brightness in 1740–1990 and median
lower snow brightness from 2190. Linearly interpolate the first dark crossing
below the separator and the final crossing into snow at 35%, 50% and 65%
of the respective contrasts above band brightness.

The windows were chosen after viewing the image. This deliberately spans
internal pale material and gives a graphical sensitivity range, with no
perspective or slope correction. The upper scale and the vertical profile
might differ in magnification. Location, layer identity, snow mixing and
post-deposition change all confound comparison. Treating the apparent
difference from March 23 as compaction or assigning the band to event 5
would exceed the evidence.

At RDWB, images 18283 and 18284 show matching material only 72 camera seconds
apart, with incompatible dates 3/32 and 3/26 in the captions. Nearby rows
24–25 on the same field day identify event 6, March 23 at about 19:41 versus
19:40 in RI table 2. Only clast sizes are specified. Image 19394 describes
a few inches of April 4 material elsewhere near RDWB and RVBM. These records
do not establish a common pit.

## Distal reports and shared photographs

* **March 22–23.** RI figures 24A and 41C both give about 1 mm at Bentalit
  Lodge. An airstrip labeled for Bentalit is 22.48 km east-southeast of
  Skwentna and is marked as a duplicate. A closed airstrip listing is 149 m
  away. The lodge uses Skwentna in its address. Treat the pair E04–05 as
  one approximate report with uncertain coordinates. E06 and E07 are
  positive traces below 0.8 mm in Fairbanks and at the Denali base camp on
  Kahiltna Glacier. July base camp station 132 lies 12.33 km from the
  printed 14 camp coordinates. A trace cannot be turned into a zero, a
  midpoint or a density for the July sample.
* **March 26.** [GVP](https://doi.org/10.5479/si.GVP.BGVN200904-313030)
  reports about 3 mm near Silver Salmon Creek Lodge. RI gives a general
  0.8–2.0 mm class. Both describe the site as 48 km south. The lodge's
  own map marker lies 55.02 km from the summit at 175°, 1.64 km from the
  National Park Service ranger station and 34.64 km from the like-named
  GNIS creek marker. Maintain the locality and amount discrepancies E08–09.
* **March 28.** Image 17521 reports less than 1 mm at Nikiski, onset about
  16:16 for roughly five minutes following event 17 at 15:29. Image 17524
  documents a 40 cm square collection in the area. Only row 2 explicitly
  gives event 17 in the archive, at a different locality. The windshield in
  image 19476 is repeated in RI figure 24E. Preserve both less than 1 mm
  and 1 mm (E12–13) as a conflict in wording. The caption's 13:19 AKDT
  matches neither 01:19 nor 13:40 in RI table 2.
* **April 4.** The series 17922–31 gives 05:55 for the explosion while RI
  gives 05:58. The Homer pile in 17922 is described as a 1 mm equivalent
  over a 20 cm square. A snow patch in 17923 gives 1 mm, 644 camera seconds
  later. Both photographs date to April 5. The 20 and 40 cm square
  collections at 059 (151 and 153) are possible counterparts, without a
  unique link. Image 17924 names Homer Spit as the view and reports
  1–1.5 mm for Homer. RI figure 24F gives 1.5 mm in a different view.
  Seldovia images 17927 and 17930 both report 1.5 mm. The photographs
  share a camera model and clocks only six seconds apart. A visual match to
  the abandoned truck site (164) and a downtown label suggesting 161 cannot
  establish both links. Those sites are 7.91 km apart. Different camera
  units or clock offsets remain possible. Image 17931 mentions Anchor Point
  and Seldovia in successive sentences. Its April 4 date favors the former
  in this traverse, with no secure station assignment. The regional maximum
  of 2 mm (E22) cannot be transferred to each town.

RI p. 23 argues that melting often stabilized the ash against reworking.
That is compatible with a measurable mass persisting after the original bed
geometry was altered. RI figure 24D also documents rapid reworking on a
paved surface. Treat cover, substrate, time of measurement and dispersion
separately. The June RNE photograph 19419 gives 2 inches on tundra without
episode separation. Images 18846–47 record later Double Glacier deposits.
Images 19145–46 on the East Shoulder raise possible current emplacement.
These are potential process checks, with no secure individual fall thicknesses.

## What could change the decision?

1. AVO received about 250 observations and 55 physical samples from the
   public, including time-incremental collections (RI p. 41).
   [Wallace and others](https://doi.org/10.1186/s13617-014-0022-6), pp. 7–8,
   describe the reporting system. A public, de-identified release preserving
   timing, surface, units and links to measured-area samples could make the
   distal reports spatially usable.
2. Original profiles or logs for 037–046, 068 and the Denali sites could
   distinguish complete beds from a subset of layers and duplicates. The
   searchable archive is limited by field width and package interpretation.
   Full appendices for [Wallace and others](https://doi.org/10.1016/j.jvolgeores.2012.09.015)
   and the [event 5 modeling study](https://doi.org/10.1016/j.jvolgeores.2012.04.025)
   were unavailable in this review. Their contents remain open questions.
3. Independently registered **mass-per-area** targets could use the larger
   inventory without substituting mass for depth. Test candidate aggregation
   rules on explicit replicates, retain different beds separately and hold
   all linked aliquots and visits out together. Keep mixed packages distinct,
   flag row 69 and test differences in the selection of grouped versus finer
   assignments before interpreting the resulting distribution.
