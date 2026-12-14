# Can the diagrams account for the published assays?

The 64 annex columns predict visible colour convincingly in the eight Harker panels. In the reverse direction, some marks have no close annex candidate. Under the stated pixel assumptions, at least **three additional plotted positions** are needed. The count changes with the support allowed to each symbol. The extra marks may reflect additional measurements, a different table revision, plotting mistakes or other unexplained figure content. We cannot recover assay IDs, field positions, bed correlations or an exact missing count from them.

[Sources and replay](../../../../sources/misti-sacarosa/c100/README.md) · [Chemical comparison](../chemistry/README.md) · [TAS plan](../../../../sources/misti-sacarosa/c100/AXES.md) · [Harker plan](../../../../sources/misti-sacarosa/c100/HARKER.md) · [Unexplained pixels](../../../../sources/misti-sacarosa/c100/RESIDUALS.md)

## Total alkalis versus silica

C100 pp. 86–87 report 68 whole-rock analyses, then list 33 andesites, 16 dacites, 12 rhyolites, 4 trachyandesites and 2 basaltic andesites, totalling 67. The **annex** contains 64 columns. Using the dry values with a linear reading of the field boundaries in Fig. 3.41 gives 30, 16, 11, 4 and 2, plus one trachydacite (031A, a flow). The interpolated dacite/rhyolite boundary below 8 wt.% alkalis runs from (69, 8) to about (73.5, 3). This is a consistency check on the plotted fields, with additional [silica-only counts](../chemistry/silica.csv). A tally of rock classes does not count field sections.

Figure 3.41 is PDF p. 89, native 1376 × 999. Every printed dry prediction falls within a quarter symbol width of some coloured pixel. This is a weak match in overlapping symbols. In the other direction, 176 blue pixels lie beyond a full width of any dry prediction. See [TAS axes](../tas/ticks.csv), [all columns](../tas/diagram.csv), [coverage](../tas/coverage.csv) and [summary](../tas/diagnostic.json). For symbols with no initial age assignment, “younger” is a scoring fallback. The any-colour check is the relevant one in such cases.

The [centre check](../tas/axes/centres.csv) uses isolated symbols Q1–4, middle symbols M1–5 and the high-silica group. Allow the 7.5 px between the centre of a triangle's box and its area centroid. We compare several recalculations with the published dry values. The best evidence for a different convention is horizontal.

| Horizontal displacement in pixels | Four isolated, median / max | Three exploratory central squares, median / max |
|---|---:|---:|
| Annex dry | 16.47 / 17.40 | 10.36 / 11.69 |
| Ten raw oxides closed to 100 with Fe₂O₃ | 16.50 / 17.32 | 10.49 / 11.79 |
| Express total Fe as FeO, then close | 1.77 / 4.42 | 0.53 / 0.71 |
| Omit Mn and P before closure | 8.12 / 10.14 | 2.73 / 4.42 |
| As received, without closure | 122.19 / 186.00 | 115.82 / 131.59 |

[Per-point errors](../tas/axes/fixed.csv) and [all alternatives](../tas/axes/performance.csv) preserve the different vertical result. For the FeO variant the four isolated symbols still have median 11.49 px vertical error using box centres and 3.99 px using triangle centroids. The partially covered 2050-year diamond remains 13.51 px off. The signs and sizes matter. No universal translation has been applied to the other checks.

In the high-silica group the FeO variant permits 16 distinct matches within 5 px when using triangle centroids, just 13 using boxes. The dry reading gives nine within 5 px either way. M1–3 have candidates 038B, 038C and 020D. Nearby M5 is consistent with 032D. M4 remains unresolved. The SW anchor 021D has no centre within 10 px among these five. [Nearest and one-to-one counts](../tas/axes/matched.csv), [reverse](../tas/axes/reverse.csv), [positions and rounding envelopes](../tas/axes/positions.csv), [visible edges](../tas/axes/edges.csv). A plot produced with iron recast as FeO is plausible. Neither the diagram nor this agreement establishes how its spreadsheet was prepared. Use the printed table for analytical comparisons.

## Eight Harker panels

Figure 3.42, PDF p. 90, native 1808 × 2794. [Separate axes](ticks.csv) have maximum fitted tick residual 0.357 px. See [panel bounds and labels](../../../../sources/misti-sacarosa/c100/harker-panels.csv). Read the apparent Ti₂O as the table's TiO₂ row conditionally. The phosphorus scale extends to −0.1. A stray zero near the K panel is not a tick for the neighbouring plot. The Al legend is masked. No dry, directly closed or FeO-converted prediction has its centre within 19 px of a plot border. For unnormalized 037C, all eight x positions are close enough to the lower silica edge that a symbol could be clipped.

The [512 projections per convention](projections.csv) compare each centre with the nearest retained colour pixel. [Scores](statistics.csv) give median/max distances 0.013/0.034 symbol diameters with the printed dry values, 0.013/0.036 closing the ten raw oxides and 0.744/4.452 on the raw values. FeO conversion gives a maximum of 1.274, or 0.195 if displaying Fe₂O₃ after conversion. Forward agreement in this plot favours the stated convention. Overprints allow multiple predictions to agree with a single patch.

The [four central squares](squares.csv) recur at consistent x positions across eight independently fitted frames. [Minimax comparisons](comparisons.csv) use the largest absolute coordinate error across all panels. The best dry candidates for M1–3 are the same 038B, 038C and 020D, within 0.725 px. The closest for M4 misses by 139 px. [Position intervals and composition totals](recurrences.csv) retain both a two-pixel and a half-symbol reading stress. For M4 the average inferred SiO₂ is 66.663 wt.% and the P₂O₅ mark reads approximately 0.010. Eight other oxide coordinates together with SiO₂ sum to 99.915 wt.% without Mn. This resembles a composition in a normalized table and does not identify its original data. A second visual reading also found the recurring M4 and near-zero P. No extra assay is attributed to either target.

### Colours as counterevidence

The TAS age key motivates an exploratory check for age coding by local sample family. [Vertical strips](strips.csv) and [exclusive colour tallies](age-colours.csv) use visible ink only. In the main tally a dry projection votes for a colour if within 2 px of it and more than 8 px from **each** other colour. Five of eight panels are required for a majority. Vary both tolerances in the table.

- 021D, the explicitly named western Sacarosa sample, has five exclusive green (younger) votes. 021A at the same coordinates but with a year discrepancy in the header link has eight blue (older). 021G and 021I have eight green each.
- 038A, B and C each have eight blue votes. 038D has eight green. 020A and 020E split similarly. 020D has only three exclusive blue votes despite an excellent direct match for square M3.
- This contradicts a simple rule assigning one colour to a whole ID stem or log if shapes, plotting convention and table are consistent. Crowding, erroneous classifications, mixed legend use and a different data revision remain possibilities. Colour is not a numerical date. In particular the blue 038C and anomalous 021D do not confirm a shared age.

## A check in the reverse direction

[Retained ink](residuals/ink.csv) and [connected fragments](residuals/fragments.csv) can be checked against the original raster. To favour explanations using published assays, remove a rectangle ±16 px in x and ±19 in y around **every** predicted centre irrespective of colour. Expand both half-widths by 0, 2, 4 or 6 px. For each remaining pixel, estimate the interval of silica centres from which a symbol could cover it. Disjoint intervals require distinct symbols. Within the same panel, differences exceeding twice either expanded half-width also force distinct symbols. This produces checkable lower bounds even if no exhaustive solution for all the ink can be found.

| Extra margin in px | Residual dry pixels | Silica alone, lower bound | Including within-panel separations |
|---|---:|---:|---:|
| 0 | 5,027 | 3 | 4 |
| **2** | **4,411** | **2** | **3** |
| 4 | 3,859 | 2 | 2 |
| 6 | 3,357 | 2 | 2 |

An especially simple [witness](residuals/witnesses.csv) at the primary 2 px margin uses MgO native (513,930), (389,990) and (382,1033). A ±18 × ±21 px rectangle cannot cover a pair. Even the two close in x differ by 43 rows. That last pixel of separation explains why the result is sensitive to margin. [Bounds](residuals/bounds.csv) retain all cases. At 2 px, allowing the union of dry, recomputed and FeO-converted footprints still leaves a lower bound of three. Omitting each known dry assay in turn increases the bound for 56 of 64, a warning that overprinting can hide known members. No unique count of omitted measurements follows.
