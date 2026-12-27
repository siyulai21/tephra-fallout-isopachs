# Tōya ash at Higashino, Fukaura

[Current survey and field revisions](outcrops.md) · [Archived edition for the checks below](https://github.com/siyulai21/tephra-fallout-isopachs/tree/249ce780bcf1d332772f42a193146e7992c42eb2)

**T040 · 12 cm at a district position.** The constraint is an existing measurement that lacked a plausible location. The [83-site survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/249ce780bcf1d332772f42a193146e7992c42eb2/data/inputs/toya-expanded-reported.csv) includes it once at **139.9583° E, 40.6633° N**. Allow roughly **2 km** for location uncertainty. The [earlier ledger](localities.csv) preserves the original exclusion and literal GIS coordinates.

## Source and section

[Machida, Arai, Miyauchi & Okumura (1987), Table 1, pp. 132–133, row 5f](https://doi.org/10.4116/jaqua.26.2_129) identifies the Fukaura locality. The [audited transcription](../../sources/toya/field-records.csv) records 12 cm. [Takarada et al. (2025), GSJ LVI 5 v03](https://www.gsj.jp/Map/JP/lvi.html#lvi05), Tōya Ash point 40, has literal 層厚 = 12 and the same 12 in the display field. These records describe one fall. Keep the unqualified centimetre reading as the complete local bed, inferred from its entry in the fall table and the explicit minimum on the adjacent 5e row. Preservation at the face is unverified. Neither source separates individual pulses at 5f. Keep one undifferentiated distal entry in the [phase register](../../inputs/toya-phases.csv).

The 27 December 2026 review used the preserved transcription and GSJ records. J-STAGE returned HTTP 503 on fresh requests for the PDF, including the Japanese and English links. The [original receipt](provenance.json) identifies the two-page extract by SHA-256 and signs the field and GIS records. The [source register](../../sources/toya/README.md) gives the full article hash. A new image of row 5f, the original field register or a surveyed position could improve this decision.

## Checking the reported degree

The GIS repeats 140.958333300° E, 40.663333331° N. The original longitude **140°57.5′** places the station across the Tsugaru mountains from Fukaura. Decreasing the longitude degree alone by one preserves the minutes and latitude. It puts 5f in the mapped locality on the west side, between 5e and 5g in the coastal sequence.

* The [Geospatial Information Authority of Japan (GSI) standard map](https://cyberjapandata.gsi.go.jp/xyz/std/14/14561/6163.png) shows 広戸 (Hiroto) and 東野 (Higashino) on one tile. At zoom 14, tile 14561, 6163, the candidate falls at (168.8, 9.8) pixels. The 東野 text centres near (75, 124), about 1.1 km southwest at 7.25 m/px. This checks the name independently of the field table. The name labels a locality, with no survey symbol. The tile SHA-256 on 27 December was `e0c5e75569e17301aa9f2f4ba1732a37b10d537a37f44c398643488bf0bff04e`.
* [GSI address search](https://msearch.gsi.go.jp/address-search/AddressSearch?q=青森県西津軽郡深浦町大字広戸字東野) returns the broader 青森県深浦町広戸 centre, 139.953644° E, 40.662735° N, about 0.40 km west. The [Fukaura geological sheet](https://www.gsj.jp/data/openfile/no0775/05026_1968/index.html) yielded no closer identification of the face. The allowance above covers the offsets to both labels with room for local relief, rounding and an unspecified historical datum. It is a working estimate. Larger errors are possible if the minutes or latitude were misprinted too.
* Distances to the other accepted sections are about 13.7 km to T039 (Kita-Kanegasawa, 5e, >15 cm), 24.4 km to T038 (5d) and 30.4 km to T041 (5g, 12 cm, Hachimori district). Keep the two 12 cm entries separate. Omitting T040 recovers the [82-site edition](tokachi-provenance.json).

To replay the positional check with the usual north-up Web Mercator tile convention, measure pixels right and down from the upper-left tile corner.

```python
from math import asinh, pi, radians, tan
lon, lat = 139 + 57.5/60, 40 + 39.8/60
x = 256 * ((lon + 180)/360 * 2**14 - 14561)
y = 256 * ((1 - asinh(tan(radians(lat)))/pi) * 2**13 - 6163)
assert (round(x, 1), round(y, 1)) == (168.8, 9.8)
assert (round(lon, 4), round(lat, 4)) == (139.9583, 40.6633)
```

## Other leads checked on 27 December 2026

Search terms included Tōya, Toya, 洞爺, 深浦, 広戸, 東野 and 鷹巣盆地. The [Ōnodai station map](README.md#takanosu-basin-high-terraces) remained unavailable at J-STAGE. Keep the other T-H terrace logs unplaced. [Shirai et al. (1997), §II.2](https://doi.org/10.4116/jaqua.36.183) describe 15–40 cm on the Anden coast, inside the 15–55 cm already represented by T044. Their 794A 1H-4-14 correlation revisits T055. The comparison at Site 797 concerns Aso-4. None adds a section.

Review of the [opening Unit 1 logs and competing widespread ash interpretations](kamikita.md), [Suzukawa quarry](sanriku.md#suzukawa-quarry) and [Tokachi logs](tokachi.md) yielded no independent thickness to add to those beds. Retain the basal minima where measured, keep flow thickness out of the fall total, and leave the unpartitioned 5f bed outside any particular Unit 2 or Unit 5–6 assignment.

[Updated receipt](higashino-provenance.json) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/249ce780bcf1d332772f42a193146e7992c42eb2/data/inputs/toya-expanded-fitting.csv)
