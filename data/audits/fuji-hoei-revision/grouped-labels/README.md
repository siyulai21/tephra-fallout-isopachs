# Can the individual phases and grouped thicknesses be added?

**Only under additional assumptions at specific sites.** The repeated grouped labels in the [2011 KML](../../../sources/fuji-1707/README.md) are incompatible with a literal reading of the lower-case range as phase names. A possible correspondence between two different naming systems works remarkably often. It still fails at several sites. Even a group with compatible file names can include material already represented in a later measured phase.

[Protocol and disclosure of preliminary inspection](PROTOCOL.md) · [Native group inventory](groups.csv) · [Station arithmetic](stations.csv) · [Plot intersections](plot-intersections.csv) · [Reconstruction code](../../../../benchmarks/pacific_hoei_groups.py) · [Checksums](provenance.json)

## The original records

The 16 point files have the same 96 locality identifiers, names and coordinates. A parenthesized label can span several phase files. There are 139 occurrences but only 45 distinct groups within sites, at 27 loc-ids. Seven specify the Roman divisions III or IV, occupying the expected files. Thirty-eight contain lower-case ranges, at 24 loc-ids. The archive has A–Q point files except J. Both letter order and the colon or semicolon in the original are preserved. Three ranges run in reverse. A single interval is counted once within its site.

For example, at KST04 (15) both H and I say `(k-l;7)` and both K and L say `(n-o:18)`. Counting printed cells gives 50. Counting intervals gives 25. Simply capitalizing the label would place the 18 in N–O. The KML already reports 24 in N alone. The [later measured phase plot](../magill-review/phase-marks.csv) gives about 24.03 there under the same station assignment. This cannot work for a single deposit on the same positive thickness scale. Similar contradictions arise at 13, 16, 20, 22 and 38. The direct uppercase reading reproduces **none** of the 38 sets of occupied files. Two ranges extend beyond Q.

## Testing an older set of bed names

The protocol tests whether ordered lower-case beds a through w might have been combined into larger groups named A through Q. There is no authoritative concordance in the sources used here. Each candidate partition assigns one or more consecutive lower-case letters to each upper-case name. One check requires complete coverage of every named phase touched by an interval. A looser check permits cutting the first or last phase. If J exists but its map file is missing, remove J from the predicted set of occupied files before comparing with the archive.

The [preliminary checks](preliminary.csv) reproduce the one-sided and erroneous alternatives declared in the protocol. The [symmetric tests](scores.csv) correct the handling of J, including intervals starting at J but visible only from K onward. All comparisons here use **only the lettering and file positions**. The number in the group never enters the assignment score.

| Convention | Partitions checked | Best group score out of 38 | Tied assignments | Best distinct patterns out of 19 | Best complete sites out of 24 |
|---|---:|---:|---:|---:|---:|
| 17 phases, complete | 74,613 | 33 | 6 | 16 | 19 |
| 17 phases, partial | 74,613 | 36 | 36 | 18 | 22 |
| 16 visible phases, complete | 170,544 | 27 | 6 | 14 | 15 |
| 16 visible phases, partial | 170,544 | 33 | 36 | 17 | 19 |

The last two columns optimize their own scores. Several repeated patterns come from the same site. Votes are counts of compatible records, with no statistical independence assumed. The [tied group-score assignments](winners.csv) and [support for each record](support.csv) preserve the non-uniqueness.

The six best complete assignments with J agree through N.

| Phase | A | B | C | D | E | F | G | H | I | J | K | L | M | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Letters | a | b | cd | e | f | g | hij | k | l | m | n | o | pq | r |

Their partitions of s–w among O, P and Q differ. Three complete-interval failures concern ranges ending at p at sites 9, 10 and 18. These stop inside pq under the proposed assignment. The other two concern the **same spelling conflict**. At 20 and 27, k–o appears across H, I, K, ending in K. At 15 and 16, n–o appears across K and L, ending in L. The last lower-case letter o cannot belong to both K and L. This contradiction survives partial coverage and the disappearance of J. A shared monotone convention fails even without a numerical search.

[Omitting all groups at one station](held-out.csv) tests dependence on that station. In the 17-phase complete check, both KST04 groups still match under every assignment with optimal agreement elsewhere. At 26 and 32, assignments fitted without those sites disagree over whether the omitted group matches. These are checks of the same source, with the label vocabulary known in advance.

## A separate obstacle when comparing later plots

The [2015 measured axes](../magill-review/README.md) provide a different check. Require just one KML site in a plot cell before using its phase reading here. The association between a map mark and its plotted value still depends on drawing order. A unique cell gives no guarantee that a later survey remeasured the same pit or used the same boundaries. For example, loc-id 33 shares its plotting cell with 31. The grouped review marks its phase correspondences unresolved. HS points in the later block may describe historical accounts.

There are **12 plotted readings within occupied group files at six sites**, plus the possible hidden J at 26 under the best complete assignments. At 36, RGZ01, H and I both read `(k-m:9)`. The proposed assignment spans H through J. Yet H plots at 10.035 ± 0.042 cm and I at 8.998 ± 0.017 cm. The H abscissa is tick 120 in both the supplementary panel and Figure 5. Even H by itself exceeds the putative total if the survey identities, conversion and boundaries are shared. The stated tolerances measure graphical precision alone. At 7 the L plot gives about 80 cm where the group h–o gives 100. Both may be real. Adding a grouped 100 to the individual 80 would still be unsafe.

At **KST04**, the direct KML numerals sum to 126. The later plotted phases A–G, J, M and N sum to 145.89 cm, close to the HS plotted 145.65 cm. The J measurement alone accounts for about 20 cm, with no corresponding point file. The two labels 7 and 18 can occupy H–I and K–L under all six best complete assignments. This would avoid J, M and N. Adding both increments to the plot subtotal would yield **170.89 cm**. This is a hypothesis for comparing sections. It has no independent standing as a measured total.

[Station calculations](stations.csv) preserve both deliberately conditional additions. `hypothetical_individual_plus_groups` uses only positive numerical KML labels plus each distinct group once. `hypothetical_plot_plus_groups` starts with measured plot values at unique cells. Both may double-count or omit units. Neither is a reconstruction input. Individual A observations require their own site, unit and preservation checks. These results concern the broader [Hōei evidence review](../EVIDENCE.md).

## Reproduction

Run at the repository root with the project Python environment.

```sh
python -m benchmarks.pacific_hoei_groups --verify
python -m pytest -q tests/test_pacific_hoei_groups.py
```

The replay checks the native point labels against the archived matrix and verifies the four input hashes and the fixed protocol. It enumerates every ordered partition. The tests compare a direct letter-by-letter implementation against the optimized interval checks at a spread of indices and for every tied group-score winner. The date and hash of the [protocol](PROTOCOL.md) identify the predeclared part of this exploratory study.
