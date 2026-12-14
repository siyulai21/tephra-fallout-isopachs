# A conditional test of grouped measurements in the 1707 files

Protocol set on 14 December 2026 before the **symmetric tests** below. The study concerns the units recorded in an archive. No fallout fit is part of this test. [Survey source](../../../sources/fuji-1707/README.md) · [Unit matrix](../../fuji-1707/layer-table.csv) · [Plot readings](../magill-review/README.md)

## What prompted the test?

At KST04, loc-id 15, H and I both say `(k-l;7)`, K and L both say `(n-o:18)`, M says 10 and N says 24. The J file is missing. Magill et al. show a measured J near 20 cm there. With a common positive thickness scale and exact site and phase correspondence, an interval including N could hardly be 18 cm if N alone were 24. Other labels extend as far as w. Do the grouped labels use earlier, finer bed names? That hypothesis might help interpret a partial total but cannot by itself supply new thicknesses. The possible connection between KST04, B042 and two columns of Miyaji (1984), Fig. 3, was already known, including approximate thicknesses, as was a proposed subtotal plus 7 and 18.

**Exploration before this protocol.** A trial on all 38 lower-case labels enumerated contiguous mappings but treated missing J asymmetrically. It allowed the final observed I to extend to J and overlooked that a first observed K could start at J. Maxima were 31 agreements with exact endpoints and 33 with partial endpoints. A further diagnostic replaced the upper bound for the *start* of K by the end of J while keeping the lower bound at the start of K, making that start impossible. Its score of 30 has no interpretive use. Preserve all three checks in the replay. No thickness or model outcome was used to score these mappings. The main comparison is an exploratory consistency test, with the following rules fixed before correcting the omission. There are no independent validation data.

## Records and identity

1. Read all 96 rows and 16 phase files. Compare the [native archive](../../../sources/fuji-1707/1-s2.0-S0377027311001879-mmc2.kmz) with the matrix. Require an identical location code and coordinates at each loc-id across the phase files. Collapse repeated occurrences of an identical parenthesized string **within a single loc-id** into one group. Preserve its original spelling, including separators, reversal and the ordered list of files in which it appears. Do not merge strings across locations. Fail closed on an unrecognized syntax, inconsistent position, disjoint set of displayed panels in one group or changed inventory.
2. There are 139 marked cells, 45 such groups at 27 stations. Seven are Roman III or IV. Check these separately against G–M or N–Q with J omitted. Score the other 38. Read `kl` as k through l. Read the two endpoints of each lower-case range inclusively in alphabetic order, preserving their printed order too. Retain the number as a label. It has no role in optimizing a correspondence.
3. Record all tested site labels, including those conflicting with direct KML values. When testing support for a possible total, distinguish phase-file labels at that loc-id from measurements on the later plots. Require a unique plot-cell correspondence or label it unresolved. Coordinates, phase name and positive numeric labels alone cannot prove equivalent preservation or sampling practice. Never interpret an empty cell as a measured zero.

## Conditional mappings and scores

* **Literal spelling.** First uppercase the entire lower-case interval directly. An endpoint beyond Q invalidates this interpretation. Otherwise compare the resulting interval with the occupied panel names after dropping J. Independently check for positive single-phase readings already within the spelled range. List contradictions where an included single reading exceeds the putative interval. This arithmetic assumes consistent phase identity and equal scales.
* **Primary.** Assign the 23 ordered letters a through w to the 17 phases A through Q in order. Each phase must receive at least one consecutive letter. Enumerate all C(22,16) = 74,613 partitions. For each source interval, map every included lower-case letter to its phase, collapse identical phase names and remove J from the resulting string. An agreement requires the remaining string to equal the recorded occupied files **and** the original interval to start and end at the outer edges of complete assigned phases. The projection allows a missing J at either end or in the middle.
* **Partial endpoints.** Use the same partitions and the same projected comparison. Permit the two boundaries to cut through their assigned phases. Such a match offers weaker evidence about whether it is possible to add a group to another value.
* **Visible phases only.** As a sensitivity, assume that the 23 letters partition into the 16 visible phase names with J absent throughout. Enumerate all C(22,15) = 170,544 ordered partitions. Repeat the complete and partial endpoint tests. This cannot establish that J was physically absent.
* **Scoring.** The primary score counts matching groups out of 38 with one vote per collapsed observation. For each of the four searches also count matching distinct patterns, one vote per combination of ordered interval and occupied files, ignoring thickness, and count stations where every scored group agrees, one vote per loc-id. Report the maximum and number of ties for each objective. Keep all tied group-score winners and the fraction of those winners supporting each group. For each station, repeat the group score omitting all its groups and report the minimum and maximum number of its agreements over all winners on the remainder. This is a dependence check on the same sample.
* **Failure.** A maximum below 38 rejects universal agreement under that convention even if most groups match. Full agreement would establish only compatibility. Tied partitions remain tied, with no preference based on chemistry, station totals, fit or published volume. Preserve exceptions. Map consistency alone never licenses redistributing totals to individual beds.

The 23-letter convention assumes no skipped letters and a common order. Original field codes, transcription errors, spatially missing strata, partial intervals or alternative compilations can violate those assumptions. Further interpretations require separate evidence.

## Fixed inputs

| Record | SHA-256 |
|---|---|
| Miyaji et al. (2011), supplementary KMZ | `a293883b7026bd874ced3d3aaa08032cd9767ab3ad4ab655513ac6db76b310b2` |
| Unit matrix | `ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c` |
| Magill phase marks | `9955f40fe823ba4b82bf06c5b2ffb5297d113a83b5a5792b6f718baa15611d73` |
| Magill HS readings | `31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14` |
