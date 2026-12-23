# What can be read in the two Orange Tuff maps?

**The available chart supports 102 provisional thickness observations, conditional on the assignments below.** They comprise 69 point readings, 29 lower limits and four upper limits. The paper documents 170 sites and explicitly points to a more complete [data release](https://doi.org/10.5066/F7SJ1JJF). The chart cannot establish how many of those sites lack a usable thickness, how many overlap on the page, how many are omitted or whether all its readings agree with the missing tables.

[Unmarked Figure 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Source and rights](../../../sources/salak-orange-tuff/README.md) · [Review ledger](localities.csv) · [Positions](positions.csv) · [Geographic registration](../registration/README.md) · [Replay](../../../../benchmarks/pacific_salak_marks.py) · [Tests](../../../../tests/test_pacific_salak_marks.py) · [Hashes](receipt.json)

## What the symbols measure

Harpel et al. (2019), p. 3, describe measuring the deposit at unreworked outcrops, rarely estimating thickness from a photograph with a scale. The map does not distinguish the photographic estimates. The exposed preserved thickness may differ from the original fallout for reasons including compaction, weathering and removal of the top. A greater-than mark supplies a minimum, a less-than mark a maximum. The labels give no independent estimate of reading error or the mechanism behind each limit.

The caption on p. 11 assigns deposit thickness to **panel a** and maximum lithic diameter to **panel b**, in centimetres. The shared key calls the dot a thickness marker, but in panel b the caption and the lithic methods take precedence. The reported maximum lithic diameter is the average of the largest five to six measured clasts at each of 43 sites. At six further sites the authors describe generally sub-centimetre lithics without measuring them. The plate contains five visible `<1` and one `>1`. We preserve the direction of each inequality and do not force the visible marks to reconcile with 43 + 6.

## Reading and checking the plate

On 14 December 2026 UTC a first analyst read the native image using direct inspection, neighbourhood enlargements and a dark-core screen. A second analyst read it separately, using their own dark-core candidates and direct visual checks. The first analyst had seen an aggregate count and a warning about the western overlap before saving the first panel transcript. The two row-level transcriptions were compared after saving the first picks. This is a second reading of one figure. The analysts share the same printed errors and the readings supply no independent field replication.

* The [first a](../../../sources/salak-orange-tuff/reading-a.csv) and [first b](../../../sources/salak-orange-tuff/reading-b.csv) data rows define A001–A108 and B001–B048 in order. These are our local keys, never inferred survey codes. Original candidate coordinates locate the inspected mark, or an approximate region to inspect for an unresolved inscription. In [positions](positions.csv), `annotation anchor` flags the latter. Never use that location as a geographic observation.
* The [a review](../../../sources/salak-orange-tuff/review-a.csv) and [b review](../../../sources/salak-orange-tuff/review-b.csv) retain the reviewer’s grouping and within-group indices. `review_row` in [localities](localities.csv) is the one-based data row of the second reading. The row permutation reconciles different enumeration orders. A046 and B017 lack independent marker positions. Of 107 other a pairs, 83 agree on the same integer pixel and the largest gap is √2 pixels. Of 47 b pairs, 33 agree and the largest gap is √5 pixels. The two literal readings differ at B020 and B026. Further uncertainty in association persists even where the labels agree.
* [Screen](screen.csv) repeats the dark-core check. Inside the map interiors and outside the scale bars, threshold grayscale below 85, compute the distance to the background, and find maxima at least 4.35 pixels deep over a 7 × 7 neighbourhood. Use the rounded centre of each connected maximum. Of 121 peaks in a, 102 fall within seven pixels of a candidate. In b, 42 of 61 do. The other peaks are in panel letters and geothermal areas. The only ledger entry with no peak nearby is the visually recovered pale B038. This screen can merge two genuine centres, miss pale or smaller symbols and produce multiple maxima inside a single large mark.
* [Ink](ink.csv) counts dark pixels in the union of discs around selected isolated marks or overlapping groups. Use radii of seven pixels and grayscale below 16 for a, six pixels and below 65 for b. Isolated controls contain 103–109 and 82–88 dark pixels, respectively. This is a check on visual morphology. Ink area is sensitive to other strokes, anti-aliasing and colour.

## Difficult assignments

| Marks | Evidence and treatment |
|---|---|
| A001, A004 | Squares for earlier accounts at approximate locations. At Cilebut the source says about 10 cm. In Bogor the plotted 25 lies within earlier 15–30 cm observations. Harpel et al., pp. 7–8, say the 2–3 m in Mohr (1944) is a translation error for 20–30 cm in Mohr (1938). Keep the historical reports apart from field dots. The newer authors did not confirm the specific original localities. |
| A005, A055 | `pr` indicates presence alone. The statement of at least 20 cm within Bogor is not assigned to the exact A005 outcrop. A regional 0.5–1 m description near the Banten border cannot be transferred to A055. |
| A026 | A dot with printed `0`. No threshold, definition of zero or exposure detail accompanies it. Keep the literal zero without treating it as a non-detection at an invented limit. |
| A045, A046 | `>230` and `300` flank the same resolvable centre near (573, 823). The dark core is 108 pixels over a 12 × 11 footprint. It resembles a single marker. Two adjacent exposures could be overprinted. Use one conditional minimum at A045. Treat 300 at that centre and dropping both as separate alternatives. No resolved second site follows. |
| A051 | A rotated 100 lies beside a dot. Heavier contour labels include units. B024 lands 26 m away. Keep 100 cm with an omission check. Cross-panel agreement corroborates a dot, without resolving the reading. |
| A061, A062 | Two 500 inscriptions share an elongated 137 pixel dark core, 11 × 14 pixels. Upper and lower centres differ by three pixels. The corresponding pair in b has a 115 pixel core, also 11 × 14. B035 and B036 are 9.15 and 19.80 m from their respective a centres, over 100 m from the other. Retain both provisionally. Test either one alone and dropping the pair. The two observations need not be independent on the ground. |
| A063 | The western reading is 15, with no visible following zero. A064 is 82. Test omission of the small reading. |
| B012, B016–B022, B025, B026 | Contours cross the dense Cibeureum group. The 1.8 inscription has no secure independent centre. The lobe B020 may belong to B022. Assignments of 1, 0.7 and 2 remain tentative. The first pass repeated 1 in the lower pair and assigned 0.7 to B020. Keep the alternate assignment in the ledger and no independent observation for B020. |
| B038 | A pale open circle lies beside 1.5. The printed key uses a solid dot. Retain as a candidate and check coincidences again without it. |

## Cross-panel position check

No values enter [registration](../registration/README.md) or matching. Compute horizontal Euclidean distances in UTM 48S, rounded to a millimetre for ties. Report both nearest neighbours and maximum-cardinality one-to-one assignments minimizing the sum of distances inside 75 or 150 m. A lost pair costs more than every feasible distance combined. The radii are diagnostics roughly corresponding to 2½ and 5 native pixels. They were chosen during exploration. They are smaller than a printed dot and do not establish common sample IDs. The common basemap also precludes interpreting the panels as two independent geographic surveys.

| Included marks | a | b | Median nearest b→a, m, graticule / terrain | Distinct pairs within 75 m, graticule / terrain |
|---|---:|---:|---:|---:|
| All inscription anchors, including tentative positions | 108 | 48 | 327.86 / 31.39 | 0 / 32 |
| Placed field symbols, including `pr` and 0 | 105 | 46 | 329.47 / 31.22 | 0 / 32 |
| Same, excluding pale B038 | 105 | 45 | 330.57 / 31.17 | 0 / 32 |

The middle comparison omits A001, A004, A046, B017 and B020. Across all six terrain calibrations withholding a geographic third and adjacent guard strips, **32 distinct pairs remain within 75 m** under each of the three screens. At 150 m the terrain result still has 32 distinct pairs. Counting the unresolved B020 independently gives a 33rd nearest match to a dot already closer to B022. The screened graticules have five distinct pairs at 150 m. See [summary](alignment.csv) and [every projected position, first and second neighbour, tie and assigned pair](matches.csv).

[Table 4 coordinates](soils.csv) provide a further check. SK12-43 is close to A082 and B043. SK11-107 and SK11-108 have identical coordinates over 550 m from the nearest marked dot on each terrain-registered panel. The ledger preserves these three records separately from plotted thicknesses. The [USGS metadata](https://doi.org/10.5066/F7SJ1JJF) give an enclosing box for the release. The sole plotted point outside that box is historical A001, north of the boundary. A point inside a rectangular envelope carries no evidence of identity with an unobserved table row.

## Replay

Use the commands in [registration](../registration/README.md#reproduce) to check raw identities, individual coordinates, decisions and the counts above. The review does not infer a thickness from a lithic diameter, contour, unquantified presence, chronology, regional maximum or nominal unit boundary. On recovery of the original release, compare its site metadata, coordinates, comments, units and limits row by row. Preserve unresolved aliases, plot-only readings and the former inputs. Recalculate any affected edition.
