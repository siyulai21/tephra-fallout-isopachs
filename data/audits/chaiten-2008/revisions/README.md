# Why two 328-station surveys differ

[Every changed record](changes.csv) · [Current input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-composite-fitting.csv) · [Superseded input kept for numerical tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-conditioning/chaiten-328/chaiten-2008-may-fitting.csv)

The earlier survey used the direct coordinates then available in the 2016 mass workbooks, registered journal maps, named readings in the text and section drawings. A follow-up search of citations to the journal study recovered the author's doctoral thesis on tephra particle morphology. Despite its title, [Alfano (2011), Appendix A3](https://doi.org/10.13097/archive-ouverte/unige:18489) gives the full station register and layer tables. This discovery required revising the geological interpretation while keeping the earlier input available to reproduce tests of numerical implementations.

The two revisions have identical site names and order. For the 67 named observations the thesis supplies UTM positions and 65 positive section sums or bounds. F26 and F30 still require map thicknesses. The 69 UTM locations including F22 and F23 also improve the registration of five map-only sites. **Of 72 affected records, 53 move, 43 change numerical thickness or observation type and 35 do both.** Eleven only change evidentiary attribution, numerical formatting or the cited source. The largest movement between fitting editions is 169.51 m at RA12. Some of the same-ID 2016 registrations already used the exact grid coordinates.

| Earlier treatment | Revised treatment | Number among affected records |
|---|---|---:|
| Point | Point | 36 |
| Point | Minimum | 32 |
| Point | Range | 3 |
| Minimum | Point | 1 |

The old map-based entry for RA08 was 14.4 cm. Its revised layer sum exceeds 20.0 cm. RM08 and RM11 each gain 5 cm below the revised minimum. F29 was previously constrained only by β ≥0.1 cm. The thesis also records 4.0 cm in ο. This unusually strong upper ash is a reason for targeted sensitivity tests. See [the columns and scale checks](../sections/README.md). The revised survey is explicitly asynchronous. The previous filename's “May” is an onset label.

## Recovery

The numerical comparison keeps the full earlier fitting CSV. The [revision script](../../../../benchmarks/andes_chaiten_revision.py) restores `lower_limit` only when `Reported_lower_limit_cm` matches the fitted endpoint, checks the resulting reported hash, converts the reported table back to fitting form byte for byte, then matches all sites in order. The revision table displays geographic movement in metres and compares lower and upper endpoints independently of harmless decimal formatting. Cited evidence and input bytes remain recoverable even when the selected source ID changed.

| Edition | SHA-256 |
|---|---|
| Superseded, reported | `54fdb2a73f164f9283fb731856795f907689518b54017a563c1098968342c21d` |
| Superseded, fitted | `f7cd88a8dc1bd2dd7d726f5fad36e6169ef96861d075c1854c97afe36df1c5cd` |
| Revised, reported | `7366cbc59c5fa647969a7e8f3fd4b955a8bda3ea7f523f5065870de4dc51552e` |
| Revised, fitted | `ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b` |

```sh
python -m benchmarks.andes_chaiten_revision --verify
```

Use `before-thesis` to reproduce the old input. `prior-positions` and `prior-values` exchange the locations and the reported observations separately on the same sites. The principal uses the revised assignments. New timing or validation comparisons should specify the full input hash.

[Back to the survey](../README.md)
