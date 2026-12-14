# The Moscow station mismatch

[Parent survey](../README.md) · [Map sources and readings](../../../../sources/mount-st-helens-1980/reinspection/wood/README.md) · [Mark ledger](marks.csv) · [Registrations](registration.csv) · [All order tests](order-challenge.csv) · [Omission design](wood-scenario-inputs.csv)

**Flag SW328 and SW344 for a paired omission.** In the [IAVCEI table](../../../../sources/mount-st-helens-1980/MSH80_location-thickness.txt), SW328 is a 1 mm reading in Moscow, Idaho. SW344 places 4 mm about 15 km farther north. The contemporary USGS field account gives 4 mm in Moscow. On all four maps, assigning the rows in geographic order places SW344 near Moscow and SW328 about 22 km south. However, allowing a single extra symbol and a missing station reverses this diagnosis. A unique relocation is unsupported. We retain the two recorded pairs in the 206-site edition, explicitly flag both in the [ledger](marks.csv) and specify a separate 204-site influence test.

The test concerns location and identity. The maps supply **no new thickness, mass, zero, limit or fitted position**.

## Start with the records

- [Durant et al. (2009)](https://doi.org/10.1029/2008JB005756), §3.1 and Table 5, give the 21 May Spencer Wood traverse as White Bird, Idaho, to Libby, Montana. The team recovered the original field maps and consulted available notebooks. Their [Fig. 1](https://digitalcommons.uri.edu/gsofacpubs/457/) labels a WOOD328 sample near Pullman, consistent with the vicinity of the digital SW328. Fig. 9 reports separate WOOD328 and WOOD1 particle-size distributions as well as WOOD288E, WOOD412, WOOD424.5, WOOD463.5 and WOOD465. Sample labels differ from those in the thickness file. Grain size and thickness may refer to different collections.
- The [USGS account on p. 583](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) reports 4 mm at Moscow on May 20–21. It contrasts this with 12.5 mm reported by Hooper et al. A [Moscow specimen on p. 673](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p673.png) has about 1 mm of dark basal ash and 3 mm of light upper ash. This is consistent with the 4 mm total. The text cites the same study and supplies no suffix. The agreement of the 1 mm basal layer with SW328 is insufficient to assign a partial bed. [Table 20](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p252.png) lists a Wood 1 chemistry sample at the Federal Building in Moscow on May 20. Its site does not establish a station identity for the May 21 traverse.
- The [US-95 sign comparison](../wood-comparison.csv) and [search record](../SEARCH.md) precede this map check. Milepost 344 lies near Moscow. Signs matching the suffixes 328 and 344 lie 18.6 km and 16.9 km from the respective digital coordinates. The contemporary road log and original notebooks remain key missing evidence.
- [Named endpoints](endpoints.csv) introduce a further uncertainty. SW230 lies 1.15 km from the White Bird place point. SW463 is 83.5 km from Libby. The next row, WH_UNKNOWN, falls **10 m** from the Libby place point. The geographic coincidence and row adjacency make a link to Wood plausible. A geocoder placing a sample at a town center would also give a close match. Retain this 1 mm entry as an unassigned Montana record. A hand inspection of the extension toward Libby found no identifiable station symbol there. The four plots test the 18 SW rows only.

## Follow the marks from south to north

Each map links to the unannotated source, the numbered map and a sheet with neighboring symbols at native size and at threefold nearest-neighbour enlargement. [Pixel positions](plate-index.csv), [second readings](../../../../sources/mount-st-helens-1980/reinspection/wood/second-reading.csv) and [figure hashes](figure-hashes.csv) allow a direct comparison. Each W number belongs to its own figure. Cards distinguish the digital millimetres from the symbol shown on the paper.

| USGS source | Survey layer | Wood marks | Numbered map | Reading cards |
| --- | --- | ---: | --- | --- |
| [OFR 80-1078, Fig. 1](../../../../sources/mount-st-helens-1980/reinspection/wood/ofr80-1078-pdf9.png) | Thickness | 18 | [F1](numbered-1.png) | [W01–18](cards-1.png) |
| [OFR 80-1078, Fig. 2](../../../../sources/mount-st-helens-1980/reinspection/wood/ofr80-1078-pdf10.png) | Mass per area | 15 | [F2](numbered-2.png) | [W01–15](cards-2.png) |
| [PP 1250, Fig. 336](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) | Thickness | 18 | [F336](numbered-336.png) | [W01–18](cards-336.png) |
| [PP 1250, Fig. 338](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p585.png) | Mass per area | 15 | [F338](numbered-338.png) | [W01–15](cards-338.png) |

The Idaho chain is recognizable by the triangular group to the south on the two thickness maps, the long sequence along the state line past Moscow, a close pair north of Moscow, and a bend east toward Coeur d’Alene. In Fig. 336 the three southern marks are **dustings**, explicitly distinguished in its caption from no ash observed. These marks have geographic counterparts on the earlier thickness map. Neither mass panel has these southern marks. If they correspond to SW230, SW242 and SW264, the three 0.0 mm entries are compatible with a trace. There is no known quantitative detection threshold. No site enters the fit on that basis.

On each plate we counted two round symbols south of Moscow, one overlapping or against the Moscow square, then two separate stations north before the close pair. An independent reader recovered the same pattern in the unmarked images. All nine repeated center readings are within one pixel on each axis of the initial picks. Both readers knew the identity question. On Fig. 338 the pair F338-W06/W07 overlaps a contour, and W07 is especially unclear. The earlier map resolves the two sites better. No new value depends on separating them.

An additional check searches four pixels each way from each pick for the strongest difference between the black fraction on a symbol template and its adjacent paper. The templates in [the code](../../../../../benchmarks/helens_wood.py) use the native symbol widths. Only F338-W07 peaks at the search edge. Its peak shifts toward the neighboring ring. Our visual picks remain the basis for alignment. This deterministic check cannot establish station identity or a statistical location error.

## Position test

Use the 18 rows in source order, which also runs south to north. Preserve the published local reversal of suffixes SW379 and SW370. On the two mass maps start with row four because the three southern symbols are absent. This is a proposed correspondence, conditional on no missing, extra or reordered stations. Thickness and loading values play no role in the registration.

First compare the Moscow square to each mark using the printed bar alone. Then fit one four-parameter similarity per panel, limited to the Wood corridor. Hold out SW282, SW328, SW344 and the reversed pair SW379/SW370. The other 13 or 10 candidate station positions provide the controls. Repeat the fit dropping each eligible control in turn. Moscow and Coeur d’Alene squares are separate checks. The same cartography was reused across editions, so the four comparisons are dependent.

| Plate | By printed scale, distance to Moscow, km, SW328 / SW344 | Largest control error, km, fitted / held out in turn | Distance to the tabulated position after alignment, km, SW328 / SW344 |
| --- | ---: | ---: | ---: |
| Fig. 1 | 20.9 / 2.5 | 3.2 / 3.7 | 21.5 / 14.1 |
| Fig. 2 | 20.0 / 3.6 | 2.8 / 3.6 | 22.8 / 15.1 |
| Fig. 336 | 26.8 / 6.2 | 3.7 / 4.3 | 21.6 / 13.8 |
| Fig. 338 | 23.6 / 0.9 | 3.6 / 4.5 | 21.5 / 14.1 |

The digital SW328 and SW344 are 0.61 and 14.95 km from Moscow. The town symbol itself falls 1.3–7.3 km from the independent place point under the local transformations. Its square is several kilometres across. Geometric station errors can be larger than scale or pixel errors. No individual symbol warrants a precise geographic reassignment. Relative separations are more diagnostic. SW344 and SW356 lie only about 1.7 km apart in the digital table. Their proposed successive marks on Fig. 1 are about 16 km apart by the original bar.

For replay let `z = x − i y` for the zero-based pixel center. The [coefficients](registration.csv) map it to `w = α z + β` in kilometres east and north in an azimuthal equidistant plane centered on the GNIS Moscow place point. WGS84 inverse geodesics provide the controls. For example, [F336-W05](cards-336.png) at (1504, 1222) gives approximately 1.7 km east and 22.1 km south. The inverse plane maps this to 46.534° N, 116.978° W. The reported position is at 46.727° N, 117.002° W. The [ledger](marks.csv) gives positions and their differences, including the range of the discrepancy when dropping each alignment control. Coordinates with additional decimals allow replay.

All four station scales are within 2% of the printed bars. Fitted scales are 0.192–0.193 km per pixel on the early plates and 0.415–0.417 on the later ones. Typical circles span 29 and 14 pixels respectively, about 6 km in either edition. The inferred SW328 and SW344 lie within 5 km of present signs 328 and 344, but using matching signs for other stations can make the disagreement much worse. For example, SW282 is within 2 km of its printed-order mark and more than 35 km from the same-number sign under each alignment. Do not shift a whole traverse to sign positions.

## Try to break the inferred match

One plausible defect in the ordered comparison is a missing association. Keeping each panel alignment fixed, remove exactly one map symbol and one table row. Pair the rest in order. Evaluate every combination by the sum of absolute position discrepancies. The [1,098 alignments](order-challenge.csv) include skips far from Moscow as well as local alternatives. They compare only arrangements with the same number of missing entries within a panel.

**The two best arrangements on every plate skip the mark south of Moscow that would have been assigned to SW328.** They assign SW328 to the Moscow symbol. They leave either SW344 or SW356 unmatched, and give a largest remaining discrepancy of 4.2–4.8 km. Either could reflect overlapping samples, a different station list, or a later compilation decision. The exercise does not estimate the probability of an omission. It shows why the distance mismatch alone cannot establish which positions to change. The underlying numbered field sheets, a contemporary road log or notes that independently identify the station, site and whole-bed reading would discriminate.

## Additional sensitivity design and result

Keep the [original eleven inputs](../scenario-inputs.csv) frozen. The existing `without-Wood` test removes all 15 positive SW rows. The new [paired omission](wood-scenario-inputs.csv), proposed after the original design and before its own fit, removes only SW328 and SW344. The other thirteen positive SW rows and both possible members of the reversed 379/370 pair remain in place. Preserve the original 20 lower-only records, six intervals and all other locations. SW356 remains because its plotted order, position and sign are mutually consistent, even though one skipped-row solution would omit it. The second arrangement tests non-uniqueness of the ordering.

The [paired omission](wood-wrapped-sensitivity.csv) passed the numerical and integration checks. Compare it with the [principal and full-traverse omission](../wrapped-sensitivity.csv). The three integrals use pointwise quartile and median maps. The ray points toward TBUNKNOWN.

| Sites retained | 25th percentile, km³ | Median, km³ | 75th percentile, km³ | SW328, mm | SW344, mm | 1 cm ray reach, km |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 206 | 0.4528 | 0.5798 | 0.7529 | 2.32 | 2.68 | 45 |
| 204 without SW328 and SW344 | 0.4602 | 0.5888 | 0.7637 | 2.42 | 2.79 | 45 |
| 191 without all positive SW | 0.4341 | 0.5634 | 0.7421 | 2.12 | 2.44 | 50 |

Removing only the disputed pair raises the median integral by 1.54%. Their regional medians at the original coordinates increase by 4.46% and 4.17%. Median changes at the other nine locations in the sensitivity table are at most 5% in magnitude. Removing the other thirteen positive SW rows as well reverses the direction of response in both volume and local predictions. These comparisons test sensitivity to the linkage decision. The two disputed rows report 1 and 4 mm, a fourfold contrast the model smooths even in the full fit. Little change in the fitted medians provides weak evidence about the station identities or the true local gradient. Keep the two flags and seek a field key.

Replay the evidence offline. Omit `--verify` to regenerate it.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_wood --figures --verify
python -m pytest -q tests/test_helens_wood.py
```

The extra fit uses the shared engine and writes a separate `wood-wrapped-sensitivity.csv`. Use the repository edition selecting the 206-site input and the same computational edition for the principal and both omission fits.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_wood --fit --checkpoints results/helens/wood-fit
python -m benchmarks.helens_wood --fit --verify
```

[Source and scenario hashes](provenance.json) · [Numeric replay](../../../../../benchmarks/helens_wood.py) · [Plate replay](../../../../../benchmarks/helens_wood_figures.py)
