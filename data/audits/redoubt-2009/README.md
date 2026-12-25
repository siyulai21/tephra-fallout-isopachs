# Redoubt, 2009 — where do we actually know the bed depth?

**Keep this survey outside the signed thickness catalog.** The Alaska Division of
Geological & Geophysical Surveys (DGGS) [MP 143](https://doi.org/10.14509/23463)
records 215 mass-per-area observations at 141 distinct reported positions. Only 20
positions have even a possible layer or sample depth in the field descriptions.
The strongest candidate for a preserved, single-event bed is **1–1.5 mm at one
site 214 km north of Redoubt**, surveyed on May 16. An eruption with many
observations of mass can still have very little direct spatial evidence for
thickness.

![Redoubt survey support and event 5 dimensions](coverage.png)

The counts on the left use the printed event-package field. Numbers from the same
place can occur under several packages. The points and bars on the right
include host material, tentative readings and repeats. A fitted density
through this cloud would conflate snow thickness, preservation, sampling and ash
mass. The [field review](FIELD.md) also finds useful reports outside MP 143,
including a March 23 snow pit and an April 4 distal transect. Known and possible
duplications, conflicting times and uncertain positions limit their use.

## What the records support

* **Event 5, March 23 at 04:30 AKDT.** Rows 6–7, 09RDJRS301A/B, describe one
  continuous, probably primary bed under 77 cm of snow. The observed interval
  D02 and 141 g/m² imply 94–141 kg/m³ if the measured mass and depth describe the
  same material and footprint. Both descriptions refer to the same site. The
  survey date is 54 days after deposition. Other distal dimensions often measure
  the zone of dispersion in snow or a surface residue after loss of structure.
* **The best challenge to withholding event 5** comes from station 068.
  Three apparent 5 mm fall records imply 526, 436 and 836 kg/m³ separately.
  Each could be real, but all three have the same words and coordinates.
  They coexist with 4 cm of dispersed material assigned to the same event.
  Choosing a single bed, adding to 15 mm or including 4 cm of snow would assign
  three different meanings to the field notes. At 14 camp, stations 130 and
  131 give 1–2 mm and 102 mm on the same date and printed coordinates under
  60 and 120 cm of snow respectively. The first implies just 3–6 kg/m³.
  A missing dash is possible in the second reading. Preserve both literal values
  pending original logs. Even accepting these uncertain sites leaves the
  proximal and transverse extent poorly constrained.
* **Event 6, March 23 at 19:40.** All 19 assigned mass positions lack a
  possible bed depth in this archive. MODIS evidence for distal deposition
  without a sampled load cannot provide a thickness or a zero.
* **Event 19, April 4.** The three possible positions in the single-event
  package are two altered or icy beds and an ambiguous 1 mm description.
  The last also gives 1 mm grains and only 2 g/m². Distal reports sometimes
  describe a town or a pile collected from a template. The near-vent
  composite of events 8 and 19 requires a separate target. For example,
  09RDKFB317-1 at RSO has 60,814 g/m² and a 2 cm **sample** thickness,
  implying 3,041 kg/m³ if interpreted as a bed. The [July 1
  photograph](https://avo.alaska.edu/image/view/18947) explicitly names the
  sample and shows partial removal. A bag used to measure area, moisture,
  4 cm lapilli and an unresolved composite make that interpretation unsafe.
* **Multiple events.** A few plausible total depths of packages are valuable
  as stratigraphy. The events covered by a package change between sites.
  Adding only the named beds would turn an unmeasured or eroded layer into an
  absence. A joint accumulation study would first need local deposition
  windows, independent preservation evidence and explicit rules for mixed
  and missing layers.

The comparison is in thickness of deposited material. [RI 2011-5](https://doi.org/10.14509/23123),
p. 23, reports **about 23 million m³ dense-rock equivalent** of total tephra
fall, a 6.3 million m³ single-event maximum and an estimated 80,000 km²
affected. These are different quantities from uncompacted bulk volume or the
area inside a specified thickness contour. The repeated AVO image-page event
summary, for example on [image 17922](https://avo.alaska.edu/image/view/17922),
says 0.02 cubic metres. A unit error appears likely given the report's 0.023 km³.
Keep the explicitly dimensioned RI value.

## Audit trail

[Sources](sources.csv) gives DOIs, download URLs, editions by SHA-256 and
specific locators. [Photographs](photographs.csv) gives individual AVO pages,
credits, caption checksums and selected full-size file hashes. No copies of
reports, camera images, personal addresses or observer lists are distributed.
Event numbers follow the principal series in RI table 2. D and E prefixes below
are audit reading identifiers.

1. [Samples](samples.csv) indexes **every** dBASE row of
   `mp143-rd-mpua-samples`, counted from 1. The point geometry agrees with all
   printed NAD83 attributes to within 0.061 m ([check](geometry.json)).
   The source's nominal handheld GPS accuracy is about 10–20 m. Agreement of
   two serializations says little about accuracy on the ground. There are 405
   sample labels and 157 station IDs at 154 distinct printed coordinates.
   `location` is the first row at the same decimal coordinates, including
   across station IDs. [Positions](positions.csv) contains only the 54 sites
   needed for selected spatial checks. [Near pairs](proximity.csv) enumerates
   all station-ID pairs within 100 m, including three with zero separation.
   Community labels on rows 1, 2 and 405 are replaced by ordinal aliases.
   Preserve `sample` and `dbf` as keys. The accession field `at_num` has
   missing and repeated placeholders.
2. Original `event_pack`, `FinalUnit` and `mpua_gm2` are retained as
   `package`, `final_unit` and `mass_g_m2`. A blank carries no observation.
   The literal `ua` package occurs on 12 records. The finer field is blank
   on 199 records. Visit and collection dates differ at row 150.
   [Group counts](package-summary.csv), [overlaps](coincident-packages.csv)
   and [repeat review](repeat-review.csv) distinguish aliquots, numbered
   layers and measured-area repeats. The 18 groups in the repeat review
   cover **all** repeated loads per package and position. A common location
   across packages establishes neither an identical footprint nor comparable
   preservation. For example, packages 5 and 6 have just one common loading
   location, 200, while 19 and 7–8 have six.
3. Manual review of the notes was accompanied by a reproducible text screen
   for length units and depth words after suppressing simple template sizes.
   Of 70 flagged rows, [42](depths.csv) support 26 candidate dimensions and
   [28](other-lengths.csv) are particle or area measures. JRS304 contributes
   two zones from the same sample. Rows 22, 30 and 397 reach the 254-character
   field width and may be truncated. Grain sizes, snow cover above an ash bed,
   template widths and collection dates are distinct from the target.
4. [Depth checks](depth-check.csv) convert lengths to mm and preserve ranges,
   approximate wording and maxima. For a candidate paired reading, dividing
   g/m² by mm yields kg/m³. Ratios are conditional unit checks. A maximum
   thickness gives only a lower ratio and a shared loading across two zones
   gives neither. Values in snow are per volume of the **entire zone**.
   No ratio is used to fill a missing depth, split an event or reject a
   transcription by a density cutoff.
5. [External readings](external.csv) record the source locator, original
   units, qualification, site and plausible shared evidence. See [field and
   archive checks](FIELD.md) before treating any of them as independent.
   [Chronology](chronology.csv) keeps AKDT and UTC separately, including
   the precursor event 0 and the additional unnumbered reanalysis rows.

## Reproduction

From the repository root, with the project environment active, the following
commands need only tracked files. The last writes fresh figure copies into an
ignored folder. The figure renderer can vary with local fonts.

```sh
python -m benchmarks.redoubt_2009 --verify
python -m pytest -q tests/test_redoubt_2009.py
python -m benchmarks.redoubt_2009_figure --output results/redoubt-2009
```

For a second extraction, place the originals listed by `file` in
[sources.csv](sources.csv) in a local folder. Use `red_full_<image>.jpg` for
the `original_url` entries in [photographs.csv](photographs.csv). The base
extraction requires MP143, MP164, GNIS, Road, Water, AV-channel, 3DEP and the
original JPEG for image 18280. It uses `ogr2ogr` (tested with GDAL 3.10.3),
Shapely, Pillow, NumPy and pyproj. The extra flags check the 29 EXIF clocks,
36 caption texts and all archived file hashes plus map anchors. Set `orig`
to the local folder.

```sh
python -m benchmarks.redoubt_2009_sources --folder "$orig" --verify
python -m benchmarks.redoubt_2009_sources --folder "$orig" --verify --clocks --gallery --receipts
```

Live web pages, service responses and periodically replaced geodata may
differ in bytes. A changed receipt requires review. The gallery-only check
compares the selected HTML-unescaped, whitespace-normalized caption text.
A source checksum verifies identity of a file, leaving the manual readings
open to independent reinspection. The [reader](../../../benchmarks/redoubt_2009_sources.py),
[checks](../../../benchmarks/redoubt_2009.py),
[plotter](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/redoubt_2009_figure.py) and
[tests](../../../tests/test_redoubt_2009.py) document the two stages.

Derived from Schaefer and Wallace (2012), DGGS MP 143, and Mulliken and
others (2018), DGGS MP 164, State of Alaska, Department of Natural Resources,
Division of Geological & Geophysical Surveys. This project selected fields,
removed personal information, normalized dates, grouped locations and
records, transcribed dimensions and added all interpretations, checks and
figures. Responsibility for those changes rests with this project. Neither the
State of Alaska nor the original investigators have endorsed these revisions.
