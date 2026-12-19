# Taal sources and independent readings

[Evidence and rights](EVIDENCE.md) · [Reproduction](CHECKS.md)

## Source identities

SHA-256 of the files checked on 18 December 2026 UTC. Download only to separate authorized storage. If an edition changes, compare the actual table, figure, credits and projection before substituting it. The smaller graphics came from individual PMC objects after a publisher image link failed.

| Source | SHA-256 |
|---|---|
| A [taal.xml](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8889389/fullTextXML) | `e2268e0c3dc1136a3311af7d49af5596c92ccb954321d1a7c040774aedc23bd6` |
| A [taal.pdf](https://pmc-oa-opendata.s3.amazonaws.com/PMC8889389.1/PMC8889389.1.pdf) | `386768a587f85193a6581ae72ac8f2189fbbd1206c7f417fe40721a4c960ec4a` |
| A [Fig. 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC8889389.1/445_2022_1534_Fig3_HTML.jpg) | `87af825a0b6695e07931a48412c723dc55092bcbf9c9ae114dc811139b49064e` |
| A [Fig. 4](https://pmc-oa-opendata.s3.amazonaws.com/PMC8889389.1/445_2022_1534_Fig4_HTML.jpg) | `e9489132b9e36709eb7a2a9adf0460098e7eeee622e69ec7b1ff68caf4a8f42a` |
| A [Fig. 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC8889389.1/445_2022_1534_Fig5_HTML.jpg) | `1df651e99d4a3193cc4c1de2cf928c9c8e973f379a6173b7ae030bfb72f3ad76` |
| A [Fig. 6](https://pmc-oa-opendata.s3.amazonaws.com/PMC8889389.1/445_2022_1534_Fig6_HTML.jpg) | `bc46920328281bf083e067e1d2e9d501888d6f8dd9f183c096fe6948cd644fc1` |
| B [XML](https://pmc-oa-opendata.s3.amazonaws.com/PMC8333357.1/PMC8333357.1.xml) | `f472efaba0148a59a3d805d82ffed63e9f58c26ba49e913459903d402a2d775d` |

## What was independent?

Six separate first readings used the [reader protocol](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `dbda64f7abe2f6bba7f2ef6cc88ba15d33e106d1` (SHA-256 `632f559bdd1ef2742766bd417ffda3ee5fd9bdcdb225969c4129370bea712a0c`). Readers knew the assignment and its limits. They saw only the stated evidence, generic workspace instructions and their own work. No general intake, shared answers, director code or external searches. The paper and graphics disclose their own results. The director already knew the publication and coordinated the later comparisons. These checks challenge interpretation and arithmetic on the **same evidence**.

Each question stopped at the first answer or its time limit, one CPU thread each. Separate local notes were fixed before subsequent comparisons. Digests below identify those notes if the workspace persists. They are not required inputs to [the public replay](CHECKS.md). The local notes, originals and temporary image probes have no guaranteed retention.

| Task, evidence and limit | First finding | Director's comparison, 18 December UTC |
|---|---|---|
| Field · A and B XML and Fig. 3, 8 min / 15 MB. Look for a direct main-event section. Flag differences over 1 mm, timing or facies conflicts. | The Talisay layers are credible. The hull does not establish an isolated section. | In the allowed source cross-check the reader added a missed ~1 m rim claim in A Par22. Confirmed on p. 4. B Par15–16 raises a mixing risk without matching the location. Preserve both qualifications. |
| Plots · Figs. 4–6 only, 7 min / 15 MB. Read axes, levels and results. Flag >10% or one last digit. | 40 cm map key, approximately 45 cm plotted. Fig. 6 implies areas about 22, 119, 433, 763, 1092, 2283, 3846 km². Near crosswind slope uncertain. | Confirmed the labels and plotted areas in the PDF. The Weibull box's inner line near 0.086 differs from the tabulated 0.09042. A deterministic result can differ from a simulated median. The graphic alone cannot define that statistic. |
| Shape · [levels](levels.csv) only, 8 min / 12 MB. Known comparisons 0.081 and 0.100. Check rank bounds and two-segment integral within 10⁻⁷ km³. | Direct endpoints 0.029677455 and 0.117665555 under stated limits. Simpson integration 0.056793575357. Both slope blocks fail. | Matched by direct strip sums, analytic integration and pair bounds. The later comparison to the supplied targets confirms both are attainable. The additional chord test extends the exclusions. |
| Weibull · levels only, 8 min / 15 MB. Given relative loss, parameter limits and cap, tolerance 10⁻⁶ km³. | 33 of 40 starts reached 0.090402390036 km³. Others stalled away from this minimum. λ hits 5 km. | Confirmed by profiling, two grids, boundary derivative and quadrature. Weakening the lower bound changes the answer. No claim of a global optimality proof. |
| Area · Fig. 4 alone, 708 × 509, 8 min / 40 MB. No area hypotheses supplied. Target 15% for enclosed areas and 10% between scales. | Tick estimates 8678, 4792, 2499 km² and scale bar 8388, 4628, 2413. Outermost stress range 7790–9161 km². | Independent higher resolution trace and ellipsoidal integration agree to within 1% on like scales. Both support sums. Shared linework leaves the GIS definition open. |
| Refit · levels only, 7 min / 12 MB. Both area interpretations, 40, 45 and 50 cm. Three integrals plus clipped Weibull within 10⁻⁶ km³. | Four of six Weibulls hit the lower bound. All six crossings at 1 m are inside the first contour. | Compared all 24 results to the archived table. Maximum difference <3 × 10⁻¹⁰ km³. An additional three-parameter solver and quadrature in log distance also agreed with that reader. |

| Record | SHA-256 |
|---|---|
| Field | `5a09273eb8aea9354efa9565e757f59ca526d7def7a0c6cb27bc99d776021d9c` |
| Field addition | `216dc9bf6d23a7508766c8abf3747ca79ff22d546ca2916c702e734322140f22` |
| Plots | `5c0d0b9d734de283ab0c35e374006b0f1618789b0fd5104b1de57f3ad52a6f12` |
| Shape | `68b551c1bb181d6e3634f36f2ef158294a241f9520c8ff507eb90f30868d6fc7` |
| Shape comparison | `a80031e17977d737bc966ec2d4c9036d5ac7c07a3891c976c640f1d55f9a7867` |
| Weibull | `6be6ef5281c19290c12820757dabf32c12ec2af221dc1b43ceb95861ddd94e65` |
| Area | `32352c0d8048fbc6830cecb621f0e1c30922c187c9b696883ace7834facd29ec` |
| Refit | `d85dfa700631057eeeae1f45fa57e24f22dc259547d7c0f5402e6c3b63b1d12b` |
