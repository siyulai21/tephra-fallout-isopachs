# R1 date and contact evidence

[Plan](AGE-CHECK.md) · [Source ledger](age-contacts.csv) · [Del Carlo dates](D18-dates.csv) · [Ordering results](../../audits/reclus-r1/ages/README.md) · [Sample review](../../audits/reclus-r1/ages/CONTACTS.md)

## Papers

Read the cited pages locally. Preserve the scans and full data at their providers. Reports of dates, signs, sample identities and observations below are factual extractions. The numerical calculations and diagnoses are ours.

| Key | Source | Evidence |
|---|---|---|
| D18 | [Del Carlo et al. (2018)](D18.md) | Tables 1 and 3, Figs. 2–3, 12 and §5.4. All 12 conventional age readings and reported calibration summaries. |
| S11 | [Stern et al. (2011)](AREA.md) | Andean Geology 38, pp. 82–97. [Table 1](S11-T1.csv) station data, [Table 2](S11-T2.csv) bed, sample and trace-element readings, [Table 3](S11-T3.csv) signed limits and additional ages in §3. One leading greater-than sign is substantive. Tables 2–3 are both on p. 88. Coordinates and site labels in Tables 1 and 2 can differ. |
| P97 | [A. Prieto (1997)](https://bibliotecadigital.umag.cl/server/api/core/bitstreams/7648b94c-83ff-4327-9a04-e73a3f5afb0d/content), *Algunos resultados de los trabajos arqueológicos en Juni Aike 2*, Anales Instituto Patagonia, Serie Ciencias Humanas 25 | pp. 138–139, 141, 143. Peat and ash position, conventional radiocarbon date Gif-10237. |
| H89 | [C. J. Heusser, L. E. Heusser and A. Hauser Y. (1989–90)](https://bibliotecadigital.umag.cl/server/api/core/bitstreams/894570ce-4e6a-41e1-b4a1-d04eee7a3146/content), *A 12000 yr B.P. tephra layer at Bahía Inútil (Tierra del Fuego, Chile)*, Anales Instituto Patagonia, Serie Ciencias Naturales 19(1) | pp. 39–40 English and Spanish abstracts, pp. 41–43 Figs. 1–3 and text. QL-4293 and QL-4294. |
| S92 | [C. R. Stern (1992)](https://bibliotecadigital.umag.cl/server/api/core/bitstreams/2320661e-bfd3-48eb-9f4e-472031fc645e/content), *Tefrocronología de Magallanes. Nuevos datos e implicaciones*, Anales Instituto Patagonia, Serie Ciencias Humanas 21 | Tables 2–3 pp. 135, 137. Sample 103 checks H89. Adding the signed numbers for 90-1 and 90-02 is a separate extension. The signs determine relative age limits. Physical positions within the sampling column are inferred from these signs. |
| S19 | [Smith et al. (2019)](https://doi.org/10.1016/j.quascirev.2019.06.001) | [Public manuscript and supplementary file](../../audits/andes-boom/witnesses.csv). Table 1 footnote a and pp. 149–151. Source for candidate benchmarks. |

PDF SHA-256 for P97 is `b648d7a6ca7075795e375184a4bb91b34cd94f94d27cea57ec3ef87c20dc4d28`, H89 `bb8e85efd820e2df53b679605814e74cb4e369d2ff3e35b18f0ca27398c4701b` and S92 `6edceb3c554ee68a3f45ec71320cd929071e992dcc1ee0035c4478b45818a246`. See the linked records for other source hashes. No date has been inferred from thickness or chemical concentration. A core interval in a sample name gives the sampled material and need not cover the whole bed.

## Calibration sources and execution

[Curve editions and hashes](age-curves.csv) from [IntCal](https://intcal.org/), retrieved 14 December 2026 UTC. Use the publications alongside the files.

* Hogg et al., [SHCal20](https://doi.org/10.1017/RDC.2020.59) and [SHCal13](https://doi.org/10.2458/azu_js_rc.55.16783), Southern Hemisphere atmospheric curves.
* Reimer et al., [IntCal20](https://doi.org/10.1017/RDC.2020.41) and [IntCal13](https://doi.org/10.2458/azu_js_rc.55.16947), Northern Hemisphere atmospheric curves. The latter reproduces the curve choice of D18.

First check the release and synthetic examples without any external data. To replay measured determinations supply the four original text files untouched. A separate contact-identification pass requires the [pinned BOOM compiler](../../audits/andes-boom/README.md) at `BOOM_CSV`. Check the original labels and diagrams by eye for the documentary step.

```sh
.venv/bin/python -m benchmarks.andes_reclus_ages
.venv/bin/python -m benchmarks.andes_reclus_orders
.venv/bin/python -m benchmarks.andes_reclus_contacts
.venv/bin/python -m pytest -q tests/test_andes_reclus_ages.py

work=$(mktemp -d)
tail -n +2 data/sources/reclus-r1/age-curves.csv |
  while IFS=, read -r curve file url doi last digest
  do
    curl --fail --location --output "$work/$file" "$url"
  done
.venv/bin/python -m benchmarks.andes_reclus_ages --directory "$work"
.venv/bin/python -m benchmarks.andes_reclus_contacts --inventory "$BOOM_CSV"
```

[Calculation](../../../benchmarks/andes_reclus_ages.py) · [Figure](../../../benchmarks/andes_reclus_orders.py) · [Contact checks](../../../benchmarks/andes_reclus_contacts.py) · [Tests](../../../tests/test_andes_reclus_ages.py)
