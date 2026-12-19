# Independent calculations for the two-phase experiment

17 December 2026 UTC · [Fixed design](PLAN.md) · [Results and interpretation](README.md) · [Tests](../../../tests/test_phase_winds.py)

The director knew the [previous radial example](../README.md) and field studies. Five specialists worked in separate contexts. The first two contributed **before design lock**, the next two knew the design but had no implementation or outcomes, and the fifth critiqued the result with the main interpretation disclosed. They shared assumptions. These checks cannot establish how a real eruption behaved.

The following condensed record preserves their questions, input editions, first answers and the subsequent comparison. Each had one numerical thread, separate temporary space and no external search or publication. Stop on completion, failed verification or budget. The director alone compared the first calculations. Digests at the end identify local notes, which may expire.

## Before calculation

**Inference, five minutes and 1 MiB.** Given a proposed comparison of positive total and fraction fields alone, seek a matched control, counterexample and feasibility limit without simulation or repository access. The reader emphasized that applying the same prior through a change of variables must give the same answer. A product of the marginal priors tests the *dependence* of the two fields, preserves neither the support nor the distribution of the individual phases in general and may allow implausible combinations. A paired log ratio alone must leave independent total weights unchanged given direct totals. Check global exchange of A and B. Never treat a ratio and its source pair as independent.

Consider equally likely total vectors (10, 1, 2) and (10, 1, 8) at a proximal, distal and held-out site. Tie the first to a constant A fraction 0.6 and the second to 0.4. With proximal measurements (6, 4) and independent log errors of SD $\log(1.5)/\sqrt{\log 9}$, the ratio of proximal likelihoods is 9. The director verified that the evidence is the same under tied and independent choices, but the probability of exceeding 5 at the hidden site is 0.1 versus 0.5. If the second total occurs with the first split, the Brier losses are 0.81 versus 0.25.

**Survey geometry, five minutes and 2 MiB.** Devise a spatial survey that could break a claim of unique recovery. At `949b4f4e390e9dbe9bacc0ca4055616e9341dedb` the reader saw only the [guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md), [field proposal](../FIELD.md) and [Pinatubo review](../pinatubo/README.md), including their examples. First suggestions included tilted lobes, alternating proximal labels and their reversal, whole missing directions, a partial last phase, and a ramp transferring material beyond the last measured component while keeping all totals fixed. The reader proposed eight folds, a 54 km disk, primary absolute log error and a 0.01 stability screen. The director chose paired sectors, a whole-plane analytic integral, probabilistic scoring and the precise [decision rule](PLAN.md#scoring-and-decisions) before the runs. The earlier memo’s radii, strengths and partial-visit scenario are proposals only.

The director checked [Paladio-Melosantos et al.](https://pubs.usgs.gov/pinatubo/paladio/index.html), Meteorological Controls, especially Figures 3, 6 and 7 and the paragraphs corresponding to decompressed lines 1055–1061 of the [archived chapter](../../../data/sources/pinatubo-1991/paladio.html.gz). Wind and eruption style can change together. The simulation isolates geometry without identifying a cause or borrowing measurements. Figure 13 and the [section audit](../pinatubo/README.md) motivate the separate time-window question.

## First calculations before comparing answers

Both calculators received only the [reader guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) and [design](PLAN.md) at `3292c0cb1ce8bbd1b3ad1602f4f8525bbf70cd91`. They verified both digests, recorded their designs and worked without seeing one another’s answers, the implementation or its predictions. The design discloses formulas, the intended equalities and the deliberately difficult cases. The director implemented the comparison separately. No scores were used to change the study roster or decision thresholds.

**Likelihoods, 12 minutes, 1 GB RAM and 8 MiB scratch.** Reconstruct four specified surveys, enumerate the whole Cartesian product using direct layer residuals and integrate squared predictive CDF error between ordered knots. Check normalization, exchange of phase names and a distribution with masses 0.25 and 0.75 at 0 and 2 scored at 1 (CRPS 0.625) within $10^{-10}$. The 28 first answers below preserve the reader’s original reporting precision. Volume means and volume CRPS are in km³. Share errors are absolute percentage points for the mean A share. The reader supplied those only for joint and free.

<details>
<summary>Independent values by world, mask, fold, noise and long-scale probability</summary>

| Survey | Method | Log total CRPS | Mean volume | Volume CRPS | A error |
|---|---|---:|---:|---:|---:|
| turned 0 1 2 0.5 | joint | 0.0009736116711613 | 0.8452869432301 | 2.62336908791e-10 | 0.9173653302009 |
| turned 0 1 2 0.5 | free | 0.0007098210611035 | 0.8442404475516 | 6.80529824315e-06 | 4.158093302104 |
| turned 0 1 2 0.5 | anonymous | 0.1105657479971 | 0.8453163193683 | 4.247321281269e-09 | — |
| turned 0 1 2 0.5 | distal | 0.09877605136854 | 0.7158108718399 | 0.05666733660232 | — |
| turned 0 1 2 0.5 | proximal | 0.1148583607949 | 0.8453656480853 | 3.507899373899e-08 | — |
| turned 0 1 2 0.5 | bound | 0.1217415800858 | 0.8503731564243 | 0.0004214764601402 | — |
| turned 0 1 2 0.5 | naive | 0.5102892706774 | 0.5071595446496 | 0.3380774272211 | — |
| turned 0 1 2 0.5 | full | 0.0004666955289993 | 0.8412065001458 | 0.0001042674794313 | — |
| recombined 1 0 0 0.5 | joint | 0.3146949268776 | 0.8457932426719 | 0.06391566972116 | 9.683816702228 |
| recombined 1 0 0 0.5 | free | 4.732083084076e-07 | 0.8452739727966 | 5.264365569021e-11 | 0.5244560630539 |
| recombined 1 0 0 0.5 | anonymous | 0.002800692550213 | 0.8729636281826 | 0.002690458430419 | — |
| recombined 1 0 0 0.5 | distal | 0.2885661591428 | 0.7382954370291 | 0.056211215786 | — |
| recombined 1 0 0 0.5 | proximal | 0.2980304154482 | 0.6322769865132 | 0.1857789382145 | — |
| recombined 1 0 0 0.5 | bound | 6.314512099191e-05 | 0.8460364688108 | 1.435688378478e-06 | — |
| recombined 1 0 0 0.5 | naive | 0.5108250302882 | 0.5071652452841 | 0.3381101631772 | — |
| recombined 1 0 0 0.5 | full | 4.661541472691e-07 | 0.8452761519484 | 4.491570026125e-12 | — |
| broad 1 2 3 0.2 | joint | 0.5585272738276 | 1.277674045306 | 0.04540673537525 | 1.543363735654 |
| broad 1 2 3 0.2 | free | 0.4214762428783 | 1.227276018496 | 0.08640385742893 | 2.838473428205 |
| broad 1 2 3 0.2 | anonymous | 0.3233827009068 | 1.273504104013 | 0.09297451280491 | — |
| broad 1 2 3 0.2 | distal | 0.4419415680542 | 1.561310285862 | 0.1718723948385 | — |
| swapped 0 3 1 0.5 | joint | 0.2650865454254 | 0.8483250087011 | 2.254697479952e-05 | 34.59246885927 |
| swapped 0 3 1 0.5 | free | 0.1956014487131 | 1.20223951998 | 0.34259040699 | 40.95829035308 |
| swapped 0 3 1 0.5 | anonymous | 0.0133764278873 | 0.9516535217026 | 0.01717430325507 | — |
| swapped 0 3 1 0.5 | distal | 0.3297879801759 | 1.210954066824 | 0.2801984480127 | — |
| swapped 0 3 1 0.5 | proximal | 0.4669918635433 | 0.8458542975861 | 5.174345416976e-07 | — |
| swapped 0 3 1 0.5 | bound | 0.4017357838376 | 1.287580241251 | 0.3780456007059 | — |
| swapped 0 3 1 0.5 | naive | 0.5049643674083 | 0.508833800414 | 0.334785677381 | — |
| swapped 0 3 1 0.5 | full | 0.3785158453528 | 1.145621804655 | 0.2427634326883 | — |

</details>

The replica initially switched **amounts** under the prescribed names. In the swapped survey above that gave joint CRPS 0.8330974060. On rereading “Keep amounts unchanged”, the reader corrected the intervention to change the reported labels before any comparison. This gives 0.2650865454. The measured values must be identical between turned and swapped. The director’s test checks this row by row. The exchange check changed total probabilities by at most $3.2\times10^{-15}$. The reader used CPython 3.12.14, NumPy 2.4.6 and SciPy 1.18.1, about 0.78 CPU seconds for the delivered computation.

**Physical integration, ten minutes and 16 MiB.** Derive the volume, compute the true 1 and 10 cm footprint areas, check the transfer and try to break the median rule without fitting. Target relative agreement $10^{-9}$ for areas and volumes, $10^{-10}$ km³ absolute for the transfer and radial brackets narrower than $10^{-9}$ km. The reader used the standard library, two periodic grids with 193 and 4,099 bearings shifted by 0.41 and 0.23 grid steps, and root brackets from the fastest and slowest rates. About 0.72 CPU seconds.

| Total | Volume (km³) | 1 cm area (km²) | 10 cm area (km²) |
|---|---:|---:|---:|
| Aligned | 0.845275409 | 11865.643149 | 2035.078437 |
| Turned and variants | 0.845275409 | 13389.907750 | 1860.272332 |
| Opposed | 0.845275409 | 14069.407120 | 1810.875983 |
| Oblique | 1.120230156 | 16741.279430 | 2658.447160 |
| Broad | 1.307084412 | 21000.445493 | 2137.472743 |

For one lobe use downwind coordinate $x$, transverse $y$ and $c=L\log(H/h)$. The contour interior is $\sqrt{x^2+y^2}\le c+bx$. Completing the square gives an ellipse with area $\pi c^2/(1-b^2)^{3/2}$. Integrating area in thickness from zero to $H$ gives the design volume. One cm over one km² is $10^{-5}$ km³. For the alternative split the ramp is the average of a step beginning at a radius uniform on [11, 26] km. Integrate the exponential tail from that radius. A second check averaged over angle first and integrated the power series for $\exp(-r/12) I_0(0.65r/12)$ over the finite complementary ramp. Both yielded **0.180097292454 km³** moved. At the 32 central ray and radius combinations the largest relative drift in total was $2.23\times 10^{-16}$ or less.

With a common set of weights and strictly decreasing radial profiles, the lower median thickness is at least $h$ precisely when the probability strictly below $h$ is less than half. This is the same test on contour radii at each bearing. Exactly half matters. Give equal probability to two 80 cm single lobes with length 6 km pointing north and south. The northward 1 cm lower median radius is **15.93 km**. Requiring at least half the probability above threshold would incorrectly extend it to **75.12 km**. The median map is the lesser of the two profiles everywhere. Its volume is only $2(\arccos b-b\sqrt{1-b^2})/\pi=0.2351$ times either draw’s volume at $b=0.65$. Smooth-field integration checks cannot alone certify a median envelope.

## Director’s reconciliation and informed critique

* The director compared the 28 delivered calculations with unrounded predictions. The maximum absolute difference over all stated scores, shares and means was below $4\times10^{-12}$ in their respective units. True areas and volumes from the separate integration agreed within $1.7\times10^{-11}$ relative and the transfer within $10^{-14}$ km³. The executable checks include the half-mass case, omitted small weights that matter, direct and factored layers, the ratio test, no withheld measurements and representative independent scores.
* A first implementation subtracted half a weighted Gini difference. Roundoff gave six slightly negative thickness scores and 66 slightly negative volume scores, all above $-5\times10^{-16}$. After the first run the director replaced subtraction by the equivalent nonnegative expectation. For two draws on the same side of truth charge the smaller absolute distance, otherwise zero. The rounded tables changed at most $1.1\times10^{-13}$ and **no paired decision row changed**. A totals-only shortcut now also conditions the unscored joint share distribution on total data. The free share prior stays unchanged. No fitting settings changed.
* Every planned fit finished. The maximum fine-grid error for fields with known volume was $6.24\times10^{-10}$ relative or less. On doubling resolution, the maximum change in median-map integral divided by true volume was 0.002779 and the maximum overlap change 0.000798. None reached the 0.005 refinement trigger. These are empirical differences. The exact-volume distribution uses complete draws and requires no map quadrature.
* **Informed critique, seven minutes, 1 GB and 16 MiB.** Given the interpretation, guide, design, four CSVs and three numerical modules at `400013d124089763107e5fa53311b4533fbc1cb2`, a fifth reader looked for leakage, prior mismatch and decision failures. All 48 comparison rows agreed to within $1.2\times10^{-10}$ (tolerance $10^{-8}$). A separate enumeration including all 64 anonymous assignments and pairwise CRPS agreed within $4.4\times10^{-11}$ for the four main methods in turned and swapped (1, 3, 2, 0.2) and recombined (0, 2, 1, 0.5). About three minutes elapsed and under six CPU seconds for checks.
* The reviewer identified the parity information and the dominance of one aligned realization (mask 1, fold 2, noise 2). The director verified both, checked the warning count and the 12–14 of 32 turned or opposed pairs per prior with gain over free exceeding 0.01. In the reviewer’s swapped example the CRPS is 0.847075 for joint, 0.004428 for anonymous and 0.000053 if the known alternation restores correct grouping. These are **exploratory**. Future surveys should separate known sampling design from phase association. No independent field claim follows.

## SHA-256 identities

The first three source digests refer to the starting revision. The guide is unchanged at the design commit. The final five entries identify the first notes before director reconciliation, including the critique which had access to outcomes.

```text
632f559bdd1ef2742766bd417ffda3ee5fd9bdcdb225969c4129370bea712a0c  reader guide
6486cc492bfadcab96335ac3b4ff6e3c433944d8dc3ba2d532983b03b05aa283  field proposal
aab2647470155ee73f1372aed2ad3e078f5b569c70ff1a86a240fbbdd873d40f  Pinatubo review
5eb903a9ed5e24b8639b61ccd845435410764c9d2085f923bd0179a0dceea369  Paladio-Melosantos chapter, compressed
7d97cb5759d15182c1550039d02eb3d618463e1b565d047d676050403b42249a  fixed design
7749a977ed8d8fad55c093cb430277334c9570152a0c0872aed4315eea6621f3  inference
ae8e85f7c3b83643489ec58f61d348465f79f1d3439ba3ac8e89ccd2800a01b9  survey geometry
749d77f538e4984e5951c260453ef90bd7768c25c49f40b158ae97be0b090db7  likelihoods
790a6b3564f0ff1bb6fda8ba9083a81137bd6f7ad6985dee030e53da6357f7bb  physical integration
985f6ec5778a09f39765b615a6824b6be364ce9abc4f5e169fde697c2517d093  critique
```
