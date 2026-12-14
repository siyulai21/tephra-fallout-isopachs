# Does the printed relief agree with the modern shoreline?

**The map is broadly consistent near the volcano.** For the 70 usable profiles in the northwestern volcanic sector, the median absolute offset is 40 m. The largest is 104 m. Several southeastern offsets exceed 400 m. The modern coastline and the edge of printed relief can differ even at a precisely registered pixel. Retain the graticule solution and the original sites.

[Design fixed before calculation](SHORE-PROTOCOL.md) · [Commit 73e24c1](https://github.com/siyulai21/tephra-fallout-isopachs/commit/73e24c16a427f9f8ce0ecb82010a136d8c6e4054) · [Profile register](shore-profiles.csv.gz) · [All summaries](shore-checks.json) · [Code](../../../benchmarks/pelee_may_shore.py) · [Source and reproduction](../../sources/pelee-1902-may-2/S3.md)

![Modern Martinique high-water outline, classified relief edges and profile offsets](shore-checks.png)

## Method and losses

The [high-water line](../martinique-2026/README.md) comes from the IGN edition of 15 June 2026. Take profiles around the exterior ring of the largest land component. The first starts 125 m from the normalized ring origin. Each step adds 250 m of map arclength. Each profile samples the nearest-pixel colour at distances −592 to +592 m, spaced 16 m apart, positive inland. The target is the apparent grey relief edge in the unaltered S3 image. The procedure ignores thickness labels as data. Related IGN ancestry and possible labels, graticules or contour interference limit its independence.

Every profile lies in the map frame. Of 2,017 lines, **1,013** failed the simple high-water geometry rule, including bays and headlands where one line can cross multiple times. Of the 1,004 remaining lines, **177** have no qualifying printed transition and **3** have multiple transitions. This leaves **824** (40.9% of all attempts). The filtering strongly changes representation. The northwest retains 165 of 248 profiles (66.5%), the southeast only 234 of 952 (24.6%). Results characterize interpretable edges under this rule. They cannot estimate positional uncertainty for all locations.

The [gzipped CSV](shore-profiles.csv.gz) preserves each arclength, modern shoreline centre in EPSG:5490, inward unit vector, screening flags, graphic transition candidates and signed distances. The trace contains 75 classifications, from seaward to inland. `W` denotes nearly white, `G` grey in the relief range and `X` anything else. For a run of at least five W followed by zero or one X and at least five G, take the midpoint between the last W and first G. Keep one qualifying run only. The code retains raw candidates even on lines rejected by the geometry rule. Offsets are quantized by the sampling step. Decimal percentiles are interpolated summaries. No subpixel ground precision follows.

## Signed comparison

Positive means that the printed relief ends inland of the reference boundary. There are 682 seaward and 142 inland unique high-water offsets. The signed median is **−40 m** and the median absolute offset is **40 m**. The selected profiles indicate an overall tendency for the printed relief to extend seaward of the high-water line. The negative regional medians on different sides of the island are difficult to explain as a single constant horizontal map translation. Clipping of the terrain, tidal definition, map scale and line orientation remain possible explanations. The contrast does not identify a physical cause.

| Region | High-water profiles | Median signed (m) | Absolute 95th (m) | Largest absolute (m) | Paired low-water profiles | Low-water median signed (m) | Low-water absolute 95th (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NW | 165 | −24 | 88 | 104 | 165 | −32 | 80 |
| NE | 247 | −40 | 152 | 488 | 243 | −32 | 126.4 |
| SW | 178 | −40 | 154.4 | 472 | 178 | −32 | 144 |
| SE | 234 | −72 | 312 | 504 | 222 | −48 | 176 |
| All | 824 | −40 | 197.6 | 504 | 808 | −32 | 144 |
| NW volcanic sector, a subset | 70 | −24 | 80.8 | 104 | 70 | −32 | 64 |

Low-water offsets use the **same profile lines**. A single water-to-land crossing is required in the modern low-water mask. Its bracket midpoint is subtracted from the graphic edge. Sixteen retained high-water lines have no unambiguous low-water bracket. Among 808 usable paired lines, the low-water median absolute offset is 48 m. The apparent sign reversal of some small offsets can reflect the eight-metre half-step. This is a sensitivity check under an alternative convention, with no tide correction to the thickness data.

## Review after calculation

Inspection used the checked original crops, with unmarked images beside marked copies. The seven private cards can be regenerated with [the same PDF](../../sources/pelee-1902-may-2/S3.md).

* **P0785 and P1197** have the largest high-water offsets, both −504 m. Each starts with just six white samples before sustained grey. Both cross smooth relief near irregular coasts. P1197 is close to the southeastern H23 symbol and a graticule. The corresponding detected low-water edge is 360 m seaward of high water on each profile. These are near the profile's seaward end and sensitive to screening.
* **P0415** has the largest absolute low-water offset, +512 m. Its high-water offset is just −8 m. The trace begins grey, passes through white and returns to grey. A narrow channel or neighbouring shore can yield one qualifying white-to-grey edge while limiting the physical meaning of the opposite bracket. Preserve this extreme.
* **P0021**, the most displaced in the near-vent NW group, has a seaward shift of 104 m. A dark dotted contour touches part of the profile. The accepted edge is at the visible relief transition, away from the dark stroke. The result stays in the summary.
* **P0176, P0663 and P0980** are the three ambiguous transitions. Their graphics contain multiple edges near headlands or small islands. None was resolved by taking the nearest edge.

The offsets test this source's registration under modern geographic assumptions. Historical station accuracy, the shoreline in May 1902 and later ash survival each require separate evidence. None of the 2,017 transects contributes a field thickness or a censoring bound.
