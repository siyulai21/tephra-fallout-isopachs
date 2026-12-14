# Which mapped point is Makuiwa MK-2?

**The proposed B067→MK-2 link fails the primary geometric check.** The 1984 mark reads 50 cm, matching the KML value for MK-2 and the approximate thickness drawn there in 1985. Yet the closest named point by the registered comparison is MK-1. The measurements are heterogeneous within exposures, and the later public field description covers only three of the five named localities. Keep B067’s location and phase unresolved.

[Preregistered protocol](PROTOCOL.md) · [Coordinates](positions.csv) · [Full enumeration](assignments.csv) · [Rankings](scores.csv) · [Forbid one label](forbidden.csv) · [Hold two links fixed](fixed-endpoints.csv) · [Receipt](receipt.json)

### Primary comparison

In the [1984 registration](../station-registration/README.md) use the positions with controls within 2.5 km withheld. Compare to [Baba et al. (2022) Fig. 1c](../baba-2022/README.md) for MK-2, MK-4 and MK-5 and KML positions for MK-1 and MK-3. Assignments below give the destinations of B060, B065 and B067 in that order. A lack of an identifiable named exposure is always possible. The 60 triples use all three marks to test the strongest hypothesis.

| Destinations | B060, m | B065, m | B067, m | Sum, m | Sum of squares, m² | Rank by squares |
|---|---:|---:|---:|---:|---:|---:|
| MK-4, MK-5, MK-1 | 102.42 | 54.10 | 66.73 | 223.25 | 17,869.56 | 1 |
| MK-4, MK-5, MK-3 | 102.42 | 54.10 | 86.96 | 243.48 | 20,978.71 | 2 |
| MK-4, MK-5, MK-2, proposed | 102.42 | 54.10 | 292.15 | 448.67 | 98,768.29 | 7 |

The proposed assignment ranks seventh by total absolute displacement and thirteenth by maximum displacement. For the maximum, the first two alternatives tie at 102.42 m. For the sums, forbidding MK-2 or MK-3 costs nothing at the optimum. Forbidding MK-1 raises the best absolute sum by only 20.23 m. Forbidding MK-4 raises it by 188.23 m and forbidding MK-5 by 154.69 m. The measurements in centimetres throughout the enumeration refer to **horizontal separation**. Output precision aids arithmetic checks. It does not resolve exact site coordinates.

B060 and B065 taken individually rank first at their proposed destinations MK-4 and MK-5, as does their joint assignment. B067 alone ranks fourth at MK-2. It lies 232.73 m from MK-5, closer than MK-2. Adding B067 to either of the other marks gives sixth or fifth place by squares for their proposed pairs, respectively. Dropping B067 could therefore preserve useful geometry without claiming an answer to its identity. The empty assignment has no score. Compare ranks for the same subset only.

### What survives the alternatives?

* **Registration dependence.** Across the twenty correlated combinations, 13 choose MK-4/MK-5/MK-1 by both total and squared displacement, four choose MK-2/MK-5/MK-1 and three choose MK-4/MK-5/MK-2. Only all-tie registrations with KML or its anchored forest positions recover the proposed triple by these measures. Those transformations include the two ties under test. Using the KML position for MK-2 against B067 in the withheld comparison reduces their separation to 175.25 m. The proposed triple then ranks third. The GLO-30 similarity registration of the same 2022 map retains seventh place.
* **Common displacement.** Pairwise separation mismatch is least at MK-4/MK-1/MK-5 in the primary frame. This cost is 123.65 m, compared with 381.94 m and eleventh place for the proposed assignment. The cost ignores orientation and mirroring. At two points, reversing the labels always ties. Agreement in absolute location need not preserve the internal geometry. Do not treat the apparent match to MK-5 as certain.
* **Conditional B065.** Hold B060 at MK-4 and B067 at MK-2. MK-5 then wins by squared and absolute costs in all twenty combinations. By maximum it can tie because a different mark sets the maximum. By internal distance mismatch MK-1 wins sixteen times and MK-3 four times. The three hypotheses share the endpoint assumptions. These comparisons supply no frequency-based confidence estimate.

### Independent textual review after enumeration

Two readers revisited the original surveys after the geometric challenge. Miyaji (1984), p. 19, describes buried wood under 10–60 cm of pumice in a valley north of Makuiwa about 2 km southeast of the crater. The promised separate forest description appears consistent with Miyaji, Noshiro and Minaki (1985), pp. 247–249. The [latter report](../makuiwa/README.md) names MK-2 and MK-4 in a channel north of Makuiwa, and MK-5 to the east. Figure 2 shows a lower contact that differs between the sites. Both Makuiwa lavas occur at MK-2, only an upper lava locally at MK-4, and a mudflow unit appears at MK-5. No column there identifies MK-1 or MK-3.

* MK-4 has a 60 cm section and large pumice and lithic clasts of 70 and 35 cm. [B060](../miyaji-review/marks.csv) gives 60 cm with maxima 75 and 35 cm. The pumice figures differ. The whole exceeds 450 cm and the later MK-4 KML sequence sums to 490 cm. This combination weighs more than proximity alone.
* The other marks lack a comparable set of direct controls. At [B067](../miyaji-review/marks.csv) the original maxima are 25 and 12 cm, at B065 they are 35 and 15 cm. The rechecked descriptions do not tie those pairs to an individual forest pit. The 1985 authors describe 10–70 cm over 1–5 m undulations and metre-scale effects of coarse ejecta. A numerical coincidence at 50 cm is weak evidence for identity. The different underlying units offer a possible future field or archival test.
* [Baba et al. (2022) §8.2](../baba-2022/README.md) directly challenge the attribution of the named brown lower beds. The geometric alternative MK-1 provides no stratigraphic proof that the same reassignment applies at that site.

Maintain the [source candidate](../opening-candidate/README.md) with B067 withheld either as a likely phase conflict at MK-2 or as a possible repeat near the MK-1/MK-3 cluster. Its earlier link to MK-2 in the [map ledger](../../../sources/fuji-hoei-revision/opening-candidate/map-review.csv) is **disputed**. Preserve the raw record. Test the old reading at its registered position, a link to MK-1, the separate omission of 62, the joint omission of 61 and 62, the full cluster omission and an unnamed independent exposure. Do not recode the named MK-1 or MK-3 measurements on geometry alone. Seek original field sheets or ground photographs with matched clast sizes, lava contacts, ash textures or site lettering.

### Reproduction

Run `python -m benchmarks.pacific_hoei_assignment --verify` and `python -m pytest -q tests/test_pacific_hoei_assignment.py` from the repository root. The [code](../../../../benchmarks/pacific_hoei_assignment.py) reads the five input hashes directly from the protocol and enforces its digest. [Tests](../../../../tests/test_pacific_hoei_assignment.py) independently check the primary distances, ties, missing labels and the conditional comparison. Each of 20 frames includes 136 assignments with all matched, partially matched and unmatched possibilities. A dash denotes an unresolved mark. No fitted fields entered the calculation.
