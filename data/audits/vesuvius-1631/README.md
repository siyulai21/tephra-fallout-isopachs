# Somma–Vesuvius, December 1631

## Local section coverage

**vesuvius-1631** · Of the previously undecided sections, 20 were judged complete and 0 partial. The paired DV logs record the main fall and late ash at the same exposure. Infer that these beds account for the local airborne succession, without inserting a separate total or any flow material.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

The principal input represents preserved primary fallout, including late ash. Of [575 reviewed records](localities.csv), 73 supply thickness at distinct coordinates. The two primary columns are disjoint. A missing layer supplies no zero. Fit an incomplete section at the preserved minimum and score it as a one-sided event. [Reported CSV](../../inputs/vesuvius-1631-airfall-reported.csv) · [Fitting CSV](../../inputs/vesuvius-1631-airfall-fitting.csv) · [Hashes](provenance.json)

- Di Vito et al. (2024), [Zenodo 10814860](https://doi.org/10.5281/zenodo.10814860), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original field database and credits](../../sources/vesuvius-pollena-472/README.md). Columns I and J give 67 main-sequence and 24 ash readings across 71 sites. At 20 the sum is available. We inferred metres from the paper, converted to cm and transformed WGS 84 UTM 33N positions to longitude and latitude. Ignore lahar columns K and L. Erosion column M applies only to 472.
- [Niihori et al. (2007), p. 131, §4.5 and Appendix 4-6](https://www.eri.u-tokyo.ac.jp/BERI/pdf/IHO82201.pdf#page=13). One approximate 40 cm total at the villa, incorporating about 5 cm of basal beds.
- [d’Oliveira et al. (2026), Table B.2 and Appendix D.1.1](https://doi.org/10.1016/j.quascirev.2026.109873). A 1 cm bed at [MONTI23-II](https://doi.org/10.1594/PANGAEA.989981) is tentatively correlated to 1631. Test omission.

Rebuild both Vesuvius inputs with `python -m benchmarks.mediterranean_airfall`. Use `--verify` to check the saved tables without rewriting them.

## Fall beds by section

The [phase table](../../inputs/vesuvius-1631-phases.csv) has 93 readings at 73 positions. On 24 December 2026 we checked the original field workbook, the [ledger](localities.csv), the villa excavation and the lake record. The signed survey already uses one value per site.

* For each Di Vito station convert I (main fallout) and J (late ash) independently from metres to cm by multiplying by 100. Exclude K and L (lahars). At 20 sites both beds have readings. Their sums reproduce the survey totals but neither cell certifies preservation of the contacts. At 47 sites only the main fall is reported and four have late ash alone. Those selected beds contribute partial sections. Blank cells supply no observation.
* At the villa, Niihori §4.5 and Appendix 4-6 show the North Wall N6 scoria and ash sequence with its upper ash. The approximately 40 cm G3C-Af package includes the roughly 5 cm lower beds. Keep the intact local total once. Do not subtract rounded values to manufacture a separate upper measurement or transfer this decision to eroded W6/W7.
* Monticchio A01 spans the local TM23-1 bed from 40 to 41 cm. Both contacts are represented. Its pulse attribution remains unknown and the proposed 1631 correlation rests on two glass analyses and stratigraphy.

## Field reconciliation

[INGV’s chronology](https://www.ov.ingv.it/index.php/storia-vesuvio/1631) and [Di Vito et al. (2024), §2](https://doi.org/10.5194/se-15-405-2024) describe a major sub-Plinian eruption beginning on 16 December. Rain, currents and lahars complicate attribution after the opening fall. Use the two fallout categories in the [database description](../../sources/vesuvius-pollena-472/zenodo-10814860.json). The authors separately describe primary ash, especially from the final phases. Six paired J values exceed I and one equals I. Appendix C5 describes a main bed and fine ash cap. We interpret these as distinct quantities. The maximum-only stress test below relaxes that assumption. We cannot demonstrate intact preservation at every exposure.

The [full workbook transcription](../vesuvius-pollena-472/workbook-rows.csv) covers 573 numbered localities (IDs 1–575 except 222 and 310) and 19 continuations with no further 1631 readings. Of the 573, 424 lack any 1631 entry and 78 have only lahar information. No reported intact surface or detection threshold justifies a zero or upper limit at those sites. Among the 71 with primary readings, 52 also have lahar information. The 67 main and 24 ash entries sum to 737 and 132 cm respectively as transcription checks. The 47 main-only and four ash-only readings (115, 383, 384, 387 for ash) give minima. The other 20 have paired measurements. No values were taken from the contours or extrapolations in Fig. 6.

**Scale and location.** The workbook lacks explicit thickness units. Interpret decimals as metres across I–L. The metre scale of Fig. 10 and K values at IDs 318, 20, 10, 34 and 308 (0, 0.45, 0.55, 1.30, 5.00) support that convention for the lahars. The fallout observations then occupy the centimetre to decimetre scale of §§3.2, 4.1 and Appendix C. This is indirect support. Direct unit confirmation and original logs at the following sites would materially improve the result.

* ID 494, Pila13, gives 62 cm in I only. Nearby Pila12 and Pila14 have lahar entries of 0.20 and 0.74 m and no primary reading. Appendix C3 and Fig. C7 describe discontinuous ash up to 5 cm at a Pomigliano exposure. No exact match permits substituting this for Pila13. Likewise Cicciano ID 20 (T11bis, 8 + 6 cm) cannot be equated to the thin ash exposure in C4 and Fig. C9. Test each by omission.
* Identical positions 103/104, 183/239 and 337/431 concern no accepted readings. Nola IDs 231–233 share the name Nola_Croce_S6 but have distinct coordinates about 8–17 m apart. Omit them together. IDs 377 and 383 are about 55 m apart. The inconsistent province labels at Striano (325/326 versus 121) do not displace the registered coordinates.
* ID 308, TR18 (30 cm), is about 730 m from the Villa Augustea location. The possible villa registration at ID 113 supplies no 1631 thickness. Use the North Wall exposure once. Niihori et al., §§4.5, 5–6 and Appendix 4-6, distinguish juvenile fallout from the overlying mudflows. Do not add the basal beds again or count the eroded west wall separately. [Maeno et al. (2009)](https://www.eri.u-tokyo.ac.jp/BERI/pdf/IHO84401.pdf) describe a thicker composite succession. The excavation proxy adds positional uncertainty. [Sources and terrain controls](../../sources/vesuvius-1631/README.md)
* TM23-1 (MON23-1, A01_40-41) spans 40–41 cm in MONTI23-II. The table gives a **1 cm bed**. D.1.1 uses only two glass analyses and stratigraphic position. The 319 BP assignment depends on the correlation. [Wulf et al. (2004), Table 1 and §§10.1, 12](https://doi.org/10.1016/j.quaint.2004.01.028) and the [earlier record](https://intchron.org/ref/wulf2007dts) give a 9 mm alternative at TM-1 and a disturbed upper sequence with a conflicting varve age near 90 ± 5 BP. Use this as a thickness substitution at the same proxy position. [A separate Monticchio study (2026), pp. 13, 18 and §5.4.1.2.3](https://doi.org/10.1016/j.quascirev.2026.110116) describes chemical overlap with other Vesuvian eruptions and missing sediment in MON16. Its 3 cm redistributed deposit cannot establish a second fallout thickness.

## Search beyond the workbook

Searched Italian and English accounts of the 1631 eruption, Somma Vesuviana and individual site names, geological and archaeological sections, Adriatic core identifiers, Monticchio records, Apulian and Balkan accounts and North African lake correlations. Reconciled the source register before considering maps. These leads did not yield another located, attributable bed.

* [Totaro et al.](https://doi.org/10.1016/j.jvolgeores.2021.107461), ND14Q_SW/15 and ND14Q-33/34, Adriatic. A centimetre-scale cryptotephra sample window does not measure bed thickness. [San Vito SV9.50](https://doi.org/10.1017/qua.2024.30) lacks a verified thickness here. [Sebkha Mhabeul Mh1](https://doi.org/10.1016/j.crte.2019.10.003) at 26 cm records burial depth. Follow up with measured contacts and secure correlations before using these as thicknesses.
* [Braccini (1632), pp. 36, 51–53](https://doi.org/10.3931/e-rara-23883) groups finger-scale accounts from Lucera, Foggia and Barletta towards Otranto. The Naples comparison conflicts with [Rosi et al. (1993), p. 157](https://doi.org/10.1016/0377-0273(93)90106-2) and rain disturbed the ash. A palmo of muddy sand and ash by a gully on the Somma–Ottajano road mixes processes. No defensible conversion to a complete local primary bed emerged.
* Darkened snow in accounts from Kotor, Bitola and Pljevlja indicates occurrence only. [Badily, p. 377](https://doi.org/10.1098/rstl.1665.0141) reports about two inches on a ship near Volos. Exposure, accumulation and retention on deck differ from an in-place terrestrial section. Preserve the reports as leads without inventing site coordinates or bounds.

## Direction and proximal fallout

[Rosi, Principe and Vecci (1993), pp. 155–157, Table 1 and Fig. 2](https://doi.org/10.1016/0377-0273(93)90106-2) reconstruct drift from east-southeast towards east-northeast during the main fall. Their Fig. 9 distinguishes subunits. [Di Vito et al. (2024), §4.1.1 and Fig. 6](https://doi.org/10.5194/se-15-405-2024) also describe late ash to the north and northeast. Keep the published outlines as comparisons. Fig. 10 concerns lahars. [Braccini (1632), pp. 36](https://www.e-rara.ch/download/webcache/1000/7363945) and [41](https://www.e-rara.ch/download/webcache/1000/7363950) supports fine ash and rain at Naples. These accounts allow some ash west of the vent. They cannot supply a zero, a convertible fallout total or a single wind direction for every phase.

The fitting coordinates leave a 214° gap clockwise from T97 (125.6°, ≥10 cm) to Pila13 (339.6°, ≥62 cm). The strongest complete eastern section T57 records 29 cm at 96°. Palma_NOV (≥42 cm), T55 (≥36 cm) and ST59 (≥35 cm) support a thick eastern group. Both the largest minimum, Pila13, and the approximately 40 cm Villa Augustea measurement lie to the north. Check those readings alongside the eastern flank when assessing any rotation. No independent control establishes the southern limit.

**Additional proximal constraint for the next edition.** Rosi et al., pp. 164–167, Fig. 6 and Tables 2–3, report 13 cm of basal sand (I) and 97 cm of main Plinian fallout (II) at the Mt Somma rim section. The disjoint units imply **at least 110 cm** at this exposure. The sample positions for I and the base and top of II give 1.8 km from the crater at azimuth 55°. The samples describe one section. Exclude overlying units from this bound. The paper describes local pinching and swelling in I.

For the [development check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e29a6ed1cc2ad445d42151b2486d275f927f0f26/docs/methods/sector-covariance.md), use that distance and bearing relative to the registered vent as a proxy. The released fit gives 21 cm there. In exploratory refits, adding the 110 cm proxy as a fitted minimum gives 45 cm at the rim. Using 97 cm from II alone gives 41 cm. No accepted row lies within 5 km. The paper gives a relative position and the crater reference needs reconciliation with the historical rim. Keep this section separate from the frozen comparison. For intake, register the section against Fig. 6 and the locator, reconcile the other profiles including San Leonardo with the workbook, then propagate the new evidence through the field atlas, partitions and release.

## Sensitivity and replay

Freeze the 73-site input, defaults and standard partitions. Before refitting, flag absolute changes above 10% in median volume or above 10 km in 1 cm reach on the bearing to TM23-1 (82.70°, sampled every 5 km). These thresholds flag dependence and do not select evidence. [All eleven variants, six site forecasts and numerical checks](wrapped-sensitivity.csv) use the direct quadrature reference of 1.11030 km³. The publication grid integrates to 1.11051 km³. All variants passed the recorded regional and integration checks.

| Evidence change | Median km³ | 1 cm reach (km) |
|---|---:|---:|
| Principal | 1.110 | 90 |
| Omit Monticchio | 0.749 | 65 |
| Replace lake thickness by 9 mm | 1.037 | 90 |
| Omit villa | 1.169 | 95 |
| Omit Pila13 | 0.972 | 95 |
| Omit lake and Pila13 | 0.682 | 75 |
| Omit T11bis | 0.768 | 85 |
| Omit three Nola_Croce_S6 sites | 1.048 | 90 |
| Omit all ash-only sites | 1.129 | 90 |
| Larger paired component as a minimum | 0.925 | 90 |
| Keep only measured beds | 1.768 | 95 |
| Workbook alone | 0.846 | 70 |

Lake attribution matters more than the millimetre difference. The T11bis omission has a volume effect comparable to omitting the lake, with little effect along the lake bearing. The direction of change when discarding all minima cautions against treating their fitted values as totals.

Run `python -m benchmarks.wrapped_angular.survey_sensitivity --verify vesuvius-1631` for the saved checks. To repeat the refits, restore the posterior and invoke the same module with `vesuvius-1631 --principal eruptions/vesuvius-1631/results/wrapped-angular-covariance` in a disposable checkout. The local refits used accelerated numerics. No validation rows were used to select settings.

### Uncertainty and transport

The [published build](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/50472935664) used Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. Its conditional 95% interval spans 0.311–4,573 km³. The local build (NumPy 2.4.6, same SciPy) produced 0.312–5,432 km³ with 201 of 131,072 draws over a million km³, versus 62 of 32,768 on GitHub. The adaptive stopping points differed. Both passed their within-run checks. Treat even the upper quantile as unstable across builds. Neither run identifies a physical maximum. The [published files](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/vesuvius-1631/results/wrapped-angular-covariance/README.md) use the GitHub build throughout.

After seeing the extreme tail we tried the existing dispersed transport option on the same input and distal partition (52 training, 19 test, two buffered). Both standard and candidate maps undershot all eight measurements and cleared seven of eleven minima. Mean measured negative log score improved from 1.486 to 1.356. Mean 95% log width fell from 4.88 to 4.02 at 8/8 coverage. At Monticchio the withheld map prediction rose from 0.083 to 0.261 cm. The candidate's conditional interval was 0.394–47.8 km³ with just 2,048 draws. The unequal draw budgets and prior exposure make this a development comparison. Keep the standard crosswind-polar fallback and the earlier 35-survey experiment unchanged.

Replay with the [original transport code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/benchmarks/compare_transport.py) at `5b8efd336`.

```python
from benchmarks.compare_transport import complete, distal, DISPERSED, using_numerics

slug = "vesuvius-1631"
digest = "8248eebac0b95b2fa68944c1ca532069e4b921f30dca5f4ea826175fe9bb5721"
with using_numerics("accelerated"):
    for mode in ("crosswind-polar", DISPERSED):
        print(distal(slug, digest, mode))
    print(complete(slug, digest, DISPERSED))
```
