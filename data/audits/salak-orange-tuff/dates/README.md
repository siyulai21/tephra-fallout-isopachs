# How tightly is the West Java Orange Tuff dated?

**The published 34.3–17.2 cal kBP bracket is conditional.** [Harpel et al. (2019), pp. 12–14 and Table 4](https://doi.org/10.1007/s00445-019-1292-y) provide eight radiocarbon determinations. None directly dates the eruption. The age of the wood used to set the younger boundary, the stratigraphic relations and the calibration assumptions each matter.

[Table 4 transcription](../../../sources/salak-orange-tuff/table-4.csv) · [Per-sample results](calibrations.csv) · [All endpoint checks](comparison.csv) · [Source and output identities](receipt.json) · [Calculation](../../../../benchmarks/pacific_salak_dates.py) · [Tests](../../../../tests/test_pacific_salak_dates.py)

## Material and superposition

* **Older limit.** Wood SK11-89, Beta309024, comes from the uppermost unit of the underlying Loji volcaniclastic sequence. The authors report 34,251–33,683 cal BP. This can supply a conservative upper age limit assuming primary stratigraphic order and wood no younger than its emplacement. The overlying erosional break and intervening soils allow a long gap. Inheritance could enlarge that gap. The source is Harpel and Kushendratno (2012), Cities on Volcanoes 7. Table 4 gives no coordinates for this wood.
* **Younger limit.** The authors and Aswin et al. (1982a) describe the tuff adjacent to Salak’s southwest debris avalanche and no tuff mantle on that deposit. They infer that the avalanche came later. WK-1202, wood from the avalanche, gives 17,945–17,246 cal BP. Table 4 calls the minimum tentative. Preservation, substrate stripping or incomplete exposure matter for the inference from absence. Even given that event order, wood can predate its burial. In years before present the conditions are $T_\mathrm{fall}>T_\mathrm{avalanche}$ and $T_\mathrm{wood}\ge T_\mathrm{avalanche}$. Neither inequality places the fall before the wood. A minimum near 17.2 cal kBP requires evidence that the wood closely dates the avalanche, or independent confirmation of the fall age.
* **Soils.** On p. 14, SK11-107 above the tuff dates to 15,220–14,762 cal BP. Underlying SK11-108 at the **same reported coordinates** gives three disjoint intervals no older than 4,960 cal BP. The reversal is thousands of years wide. The authors invoke later carbon input and treat the soil ages as minima. Underlying SK12-43 at the second site gives 11,245–11,185 cal BP. An underlying soil with later inputs does not yield an unconditional lower or upper limit. The dates and two positions give contextual information, without a thickness or a unique identity among the thickness marks.
* **Cores.** WK-5234 (printed `Wk-5234`) at Rawa Danau and GrN-11791 and GrN-10522 at Situ Bayongbong concern sections lacking an identified macroscopic layer over parts of their record. Preservation, dispersal, cryptotephra, core recovery and possible offsets in lake carbon remain unresolved. The authors’ proposed age older than 19.6 cal kBP from these cores stays tentative. No zero, detection limit or quantitative age threshold follows.

**Outstanding test on WK-1202.** The citation is Akhmad Zaennudin (1988), *Phreatic eruption deposits on Salak Volcano Bogor West Java – Indonesia*, Diploma in Applied Science thesis, Victoria University of Wellington. On 14 December 2026 UTC, title, author and sample searches of DataCite, Crossref, Figshare, Internet Archive and the accessible paper collection yielded no direct log. The Victoria catalogue required client-side access. The archive and New Zealand National Library routes did not provide the thesis. [Hogg, Lowe and Hendy (1987), pp. 263–301](https://doi.org/10.1017/S0033822200056976) gives a laboratory reporting convention but no identified WK-1202, Bogor or Salak entry in the searchable text. The [Waikato laboratory](https://www.waikato.ac.nz/research/research-services-facilities/radiocarbon-dating/) links regional and archaeological databases. No sample submission sheet was established. Verify the thesis, original laboratory record, deposit position, state of the sampled wood, transport and any demonstrably in situ attachment or outer growth at burial. Bark alone can survive transport or a lag before entrainment.

## Rechecking the printed error label

Both the conventional and calibrated age columns in Table 4 are headed **2σ**. Its footnote specifies OxCal online 4.3 with IntCal13 and default settings. We tested whether the conventional ± values were used as one standard deviation (divisor 1) or two (divisor 2). The published calibrated ranges were held fixed. We kept the three individual intervals for Beta309018 when calculating their total probability.

| Reading of conventional ± | Mean absolute difference from printed outer endpoints | Largest difference | Probability in the published intervals across eight determinations |
|---|---:|---:|---:|
| One standard deviation | 6.75 yr | 28 yr | 95.39–96.57% |
| Two standard deviations | 151.63 yr | 400 yr | 99.03–99.99% |

The first reading better reproduces **each of the eight** pairs of outer endpoints by the sum of their absolute differences. The laboratory’s [1987 date list, p. 264](https://doi.org/10.1017/S0033822200056976) also describes conventional ages in years BP ± one standard deviation. This is strong evidence about the numerical convention used for calibration. The calculations do not verify laboratory-specific errors in the original sample records. Both interpretations remain in the release.

### Dependence on the calibration curve

The following are annual-grid 95.45% highest-density sets for the two wood samples, in cal BP from younger to older, using the conventional ± as one standard deviation. For example the southern 2020 curve gives a disjoint region for WK-1202.

| Curve | WK-1202 | Beta309024 |
|---|---|---|
| IntCal13 | 17,241–17,942 | 33,681–34,247 |
| IntCal20 | 17,289–18,118 | 34,098–34,610 |
| SHCal20 | 17,131–17,247 and 17,253–17,993 | 34,076–34,585 |

The [complete table](calibrations.csv) also includes SHCal13. Replacing IntCal13 with either 2020 curve moves the oldest wood endpoint by over 330 calendar years. Java lies south of the equator near seasonally shifting tropical circulation. The two hemispheric curves test alternatives. No local air-mass weighting, reservoir correction, carbon mixture or eruption-age posterior has been estimated. The substrate age and superposition issues cannot be resolved by narrowing a calibration interval.

## Calculation and replay

For a conventional determination $d\pm s$ in radiocarbon BP, let $m(t),c(t)$ denote the interpolated curve mean and standard deviation. For each reading of $s$ we calculated

$$
p(t\mid d)\propto\{s^2+c(t)^2\}^{-1/2}
\exp\{- (d-m(t))^2/[2(s^2+c(t)^2)]\}.
$$

We used uniform calendar support from 0 to 50,000 cal BP, linear interpolation of mean and standard deviation, and independent Gaussian measurement and pointwise curve errors. We normalized each determination separately. The highest-density set includes all grid points tied at the probability threshold. We kept each disjoint block. [The outer endpoint comparison](comparison.csv) weights all 16 endpoints equally. An annual grid permits checking rounded reports, while an independent quarter-year grid changed the outer endpoints by at most 0.75 yr. This is a resolution check. It does not imply subannual precision of the dates. Different rounding, smoothing and density thresholds can change short secondary modes. This calculation does not implement OxCal or model correlations between dates.

Download the four signed source editions from [IntCal](https://intcal.org/curves.html) for a full replay. They are documented in [Reimer et al. (2013)](https://doi.org/10.2458/azu_js_rc.55.16947), [Hogg et al. (2013)](https://doi.org/10.2458/azu_js_rc.55.16783), [Reimer et al. (2020)](https://doi.org/10.1017/RDC.2020.41) and [Hogg et al. (2020)](https://doi.org/10.1017/RDC.2020.59). From the repository root with project dependencies installed, use

```sh
python -m benchmarks.pacific_salak_dates --verify
python -m pytest -q tests/test_pacific_salak_dates.py
mkdir -p results/salak-curves
for curve in intcal13 shcal13 intcal20 shcal20
do
    curl -fLsS "https://intcal.org/curves/$curve.14c" -o "results/salak-curves/$curve.14c"
done
python -m benchmarks.pacific_salak_dates --curves results/salak-curves --verify
```

The first two commands need no network or curve files. The final command checks all four source hashes, recomputes the 64 calibrations and compares the output bytes. To inspect new calculations separately, replace `--verify` on the last line with `--out results/salak-date-check`. The transcript is adapted from Table 4 of Harpel, Kushendratno, Stimac, Avendaño Rodríguez de Harpel and Primulyana (2019), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We separated intervals from probability percentages and normalized line breaks, negative signs and thousands separators.
