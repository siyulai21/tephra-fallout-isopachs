# Dos Herraduras, the two bone assays

**Keep the >40 cm sheltered-bed report separate from both dates.** The measured objects overlap in reported depth. Their order relative to the fallout remains uncertain. Even the most permissive error correlation cannot reconcile the two conventional radiocarbon determinations within five reported standard deviations under a common-mean interpretation. Neither that discrepancy nor a closer match to other dates identifies which object best records the age of the eruption.

[Proposed test](../../../sources/reclus-r1/DH-CHECK.md) · [Assay transcript](../../../sources/reclus-r1/herraduras/assays.csv) · [Facsimile locators and hashes](../../../sources/reclus-r1/herraduras/documents.csv) · [Shelter setting and location](../stern/README.md) · [Other dated contacts](../ages/CONTACTS.md)

## What is attached to what?

- **Adjacent shelters.** Massone (1991) pp. 112–113 calls the site Dos Herraduras or Cerro Benítez 2. The 1982 eastern excavation is distinct from the 1990 western test B1 and the 1991 western A2 and A3. Borrero et al. (1991) pp. 106–107 and Fig. 3 describe the western exposure and discuss the eastern one. Its depth to 1.10 m and the lower horizon to 1.60 m are stratigraphic depths. The ash thickness cannot be obtained by subtraction. The earlier Reclus attribution discussed by Massone was from eastern ash. He notes western bones in and around the ash, sand above and clay below, with possible disturbance. Muñoz (1997), p. 205 identifies Dos Herraduras 3 (DH3) with the west.
- **Animal.** Favier Dubois and Borrero (1997, F97), pp. 209 and 211–212, describe a partly articulated ground sloth, thousands of dermal ossicles, the possibility of one individual, and evidence of erosion with a long hiatus. Borrero et al. (1997) p. 109 also mention carnivore damage at Alero 3. The punctured femur is an informative taphonomic observation. There is no secure link here from that bone to either lab number.
- **Contact and depth.** F97 p. 212 explicitly names Alero Dos Herraduras 3, places AA12574 between −30 and −50 cm and LP421 at −40 cm, and explicitly questions whether the carcass or tephra came first despite describing ash over the remains. We preserve the absolute depths in the transcript. The common depth is insufficient to order the objects or identify a single carcass. The higher aeolian dates in F97 are separate.
- **Two assays, three labels.** Martinic (1996, M96), p. 319, prints A-7233 (AA-12574) 12,825 ± 110 as bone and LP-421 11,380 ± 150 as Mylodon bone. The former cites Martinic (1994), described p. 323 as an unpublished final report on man and megafauna caves, National Geographic Society project 47 49-92 (as spaced in the reference). The latter cites unpublished Borrero et al. Borrero (1997, B97), Tables 3–4 pp. 96–97, retains both at Dos Herraduras 3, specifying Mylodon rib for LP-421 and Mylodon bone for AA-12574. The star on LP-421 denotes last dated appearance in that table. It is not a rejection mark. A-7233 is an alias, with no evidence for a third independent age. We found no sample-specific pretreatment, dated carbon fraction or laboratory correction in these reports. Do not infer collagen extraction, ultrafiltration or an instrument from the number alone.
- **Bed.** Stern et al. (2011, S11) §3.2.1, p. 88, describe >40 cm of R1 ash containing a bone, give 12,825 ± 110 alone citing F97, and note minor biotite. That reading is supported as an associated-object citation only. There is no stated reason here to discard LP-421. Table 1 locates the excavation at the shelter group and Table 2 lacks an explicit DH row. The citation to [Stern (2008)](https://doi.org/10.1007/s00445-007-0148-z) alongside the thickness is an unresolved direct-source lead. We could check its publisher record but could not verify a section log there. Preserve the S11 report at the group level. It cannot be assigned securely to the same western pit as the dated objects or interpreted as a lower bound on nearby open-ground thickness.

The follow-up on 14 December 2026 included the Universidad de Magallanes repository under *Herraduras*, *Alero Dos Herraduras*, *Mylodon*, *Reclus* and author names, the journal scan of F97, author and laboratory-code searches and the cited antecedents. In the public, scrubbed [p3k14c 2025.07 compilation](https://doi.org/10.5281/zenodo.16394072), a text search of `inst/p3k14c_scrubbed_fuzzed.csv` for Herradur, LP-421, AA-12574 and A-7233, also allowing no hyphen, returned DIC-2622 at Alero Dos Herraduras and neither bone code. No locations were taken from that file. A compilation aimed at archaeological dates has limited coverage of faunal samples. Non-recovery there cannot establish rejection. No later source checked explicitly superseded LP-421. The 1994 report, original laboratory records and an excavation-specific section tying the bed measurement to the dated material remain the decisive leads.

## Conditional disagreement in conventional years

Let the two errors have zero mean, stated standard deviations 110 and 150 yr, and correlation ρ. With a common conventional radiocarbon mean the signed difference has expectation zero and variance (150 − 110)² + 2(1 − ρ)150·110. The observed absolute difference is **1,445 yr**. Both endpoints below are attainable for perfectly correlated errors. The last column is the smallest fixed shift in the favourable direction reaching a discrepancy of two standard deviations.

| Assumed ρ | SD of difference, yr | Absolute standardized difference | Gaussian two-sided area | Variance-only upper bound | Shift, yr |
|---:|---:|---:|---:|---:|---:|
| −1 | 260.00 | 5.558 | 2.73 × 10⁻⁸ | 0.03238 | 925 |
| 0 | 186.01 | 7.768 | 7.95 × 10⁻¹⁵ | 0.01657 | 1,073 |
| +1 | 40.00 | 36.125 | 9.19 × 10⁻²⁸⁶ | 0.000766 | 1,365 |

[Full results](differences.csv). For a Gaussian difference use erfc(|z|/√2). With only the common mean and variance assumptions, Chebyshev gives at most 1/z². Unequal biases, different true ages, preservation, material quality, unreported error or incorrect association would change the interpretation. These retrospective tests were prompted by the discrepancy. The shifts are arithmetic sensitivities, with no estimated laboratory adjustment or demonstrated contamination.

## Calendar comparison

Calibrate each separately as terrestrial Mylodon bone using [SHCal20](https://doi.org/10.1017/RDC.2020.59) under the [existing conventions](../../../sources/reclus-r1/AGE-CHECK.md). The conditional medians and central 95% intervals are 15,268 (14,927–15,600) and 13,246 (12,944–13,501) cal yr BP respectively. [Calibrations](calibrations.csv) retain the split high-density regions and edge masses. [Resolution checks](resolution.csv) give maximum reported quantile changes under 0.014 yr from annual to quarterly grids and relative differences under 1.4 × 10⁻⁶ between annual normalization and 24-point Gauss–Legendre integration over each interpolation segment. These small numerical differences do not assess accuracy of the objects or their relationship to the eruption. No order constraint, pooled age, eruption likelihood or preferred determination is supplied.

## Replay

After the R1 age and source checks, run the following from a checkout. The first command uses the stored age and curve receipts, rechecks their identities and recomputes all error-correlation results. For complete calibration set `D` to an external directory with `r1-shcal20.14c` from [the curve inventory](../../../sources/reclus-r1/age-curves.csv). The source inventory records the exact consulted papers. No restricted publication files are needed in the checkout.

```sh
python -m benchmarks.andes_reclus_herraduras
python -m benchmarks.andes_reclus_herraduras --directory "$D"
python -m pytest -q tests/test_andes_reclus_herraduras.py
```

Only use `--write` with the original curve when deliberately replacing [the checked results](files.json).
