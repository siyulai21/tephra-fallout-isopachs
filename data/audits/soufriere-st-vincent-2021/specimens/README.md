# What can the Ragged Point ash and related specimens establish?

[Observation ledger](observations.csv) · [Source locations and hashes](sources.csv) · [Geographic checks](links.json) · [Workbook and unit checks](source-checks.json)

[Elliott et al. (2025)](https://doi.org/10.1029/2025GB008560) compare ash from La Soufrière, Tajogaite and Eyjafjallajökull. Their specimens help establish presence, collection circumstances and possible repeated use of material. **No depth or loading enters an inversion here.** Their [data record](https://doi.org/10.17604/x1n6-r149) describes iron concentrations and particle-size measurements. In the [supplement](https://deepblue.lib.umich.edu/bitstreams/87efc7a3-1cda-491f-aeaf-2f776b0f7219/download), S6's minimum 5 mm refers to powder pressed into an XRF sample holder.

## St Vincent ash on Barbados

- Elliott §2.1, S2 and S10 distinguish ash collected atop a Whatman 41 filter on a sheltered high-volume sampler 17 m up a tower on 10–11 April 2021 from *Test Ash* gathered from several surfaces including roof and railing during 10–14 April. The first sample was loose material poured from a saturated filter. Rain may have affected the second. Neither provides a complete catch per unit ground area. [Elliott et al. (2024)](https://doi.org/10.3389/fmars.2023.1308689) §§2–2.1 likewise use loose filter-top ash from this site and month. Independence is unestablished.
- The 2025 and 2024 papers print 13°6′ N, 59°37′ W for Ragged Point. [Royer et al. (2025)](https://doi.org/10.5194/acp-25-5743-2025) §2 repeat the position in a 2020 aerosol campaign. Yet Elliott Fig. 1b places the station in the east of Barbados. The [Gaston archive](https://doi.org/10.17604/k869-9c71) explicitly locates earlier Ragged Point aerosol collections at 13.16504° N, 59.43207° W, just 8.8 m from [NOAA station RPB](https://gml.noaa.gov/dv/site/site.php?code=RPB) and **21.27 km** from the printed coordinates. Repetition of the latter does not establish its accuracy. This is the University of Miami Barbados Atmospheric Chemistry Observatory, distinct from the Barbados Cloud Observatory.
- Neither position resolves the individual 2021 sampling points. Even the closest of the four [published Barbados candidates](../barbados-coast.csv) is 4.21 km from the printed location and 19.34 km from the historical aerosol location. Preserve the [original sample and time distinctions](../survey-overlap.csv). No candidate is relocated, linked to the filter as an independent loading, or allocated to one of the two early units.

## A separate density problem

The approximately 2.71 g/cm³ quoted for La Soufrière in Elliott S12 is a **whole-rock regression estimate**, inappropriate for converting a loose areal deposit load to depth. [Hornby et al. (2023)](https://doi.org/10.1038/s41598-023-41412-x) Eq. 8 gives `4 − 2.3 × silica mass fraction`, with overall R² of 0.57 and poor fit within the arc series. Deposit packing, porosity and water content remain unknown. An additional unit ambiguity precedes even this regression.

S12 Eq. S1 prints S in the silica numerator. Read it conditionally as Si, consistent with the text and the distinct sulfur entry. S12 refers to S2 for oxide assignments, but the list is in **Table S4**. S2 labels its XRF spot averages atomic percent. For relative abundance `x` of element E, atomic weight `A` and oxide EₐOᵦ, the oxide mass contribution on an atomic basis is `x × (A + 15.999 b/a)`. For an elemental mass basis divide that expression by `A`. Normalize each silica contribution by its own sum across S4, using FeO and SO₂ as printed. S2 already excludes one likely olivine spot from CV-West. Cu, Zn, Sr, Zr and Rh lack S4 oxides. Only Sr and Zr in CV-West and Sr in CV-South have positive displayed means among those omissions.

| Specimen | S12 silica | From atomic % | From mass % | Implied total Fe by weight, atomic / mass % interpretation |
|---|---:|---:|---:|---:|
| La Soufrière | 0.56 | 0.5147 | 0.5606 | 9.08% / 4.97% |
| CV-West | 0.43 | 0.3608 | 0.4278 | 19.36% / 11.54% |
| CV-South | 0.45 | 0.3786 | 0.4455 | 16.43% / 9.72% |

The mass interpretation reproduces all three rounded silica values. Treating each displayed mean as independently rounded by up to ±0.05 percentage point, truncating at zero and varying numerator and competing terms in opposite directions, still leaves **every** atomic result below the printed values' rounding ranges. These envelopes address digit precision only. A second calculation from independent transcription matched the fractions to within 0.000002.

Elliott §3.1 gives total Fe by digestion of 4.9% for La Soufrière and 9.0 ± 0.3% across three La Palma specimens. This favours a mass interpretation as a consistency check, but the CV-West estimate still differs, the XRF spots are heterogeneous, the specimens entering the two averages differ and their oxygen and mineral assumptions matter. S2 and S12 support a dimensional discrepancy. They leave the original instrument output and the actual basis of the table unresolved. Neither resulting density is a measured bulk bed density.

## Same papers, different La Palma sites

The [Hornby workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC10514198.1/41598_2023_41412_MOESM2_ESM.xlsx) gives sample coordinates in M/N of Table S1. F/G repeat one location across all three La Palma rows. WGS84 geodesics compare the published M/N positions and Elliott's degree-minute coordinates against [579 positioned historical entries](../../tajogaite-2021/localities.csv) and 282 distinct fitted records. Coordinates in these papers are treated as WGS84 for comparison. Unknown datum, rounding and GPS errors preclude precise identity.

- **East.** Brush collection from a ferry-port concrete block at 16:56 on 24 October 2021 followed likely rain exposure on 23–24 October (S2). The nearest archived entry S054 at 382 m has a later printed zero. The closest fitted input is 2.85 km away. Presence on the block establishes neither an error in the later observation nor a full deposit.
- **West.** Hornby row 39 LP-15 from floor tiles during 24–28 October and Elliott's 28 October doorway sample are just 6.4 m apart with near-matching accommodation names and shared collector context. Hornby p. 15 characterizes October material as collected directly from fallout. Elliott S2 explicitly describes dry, reworked material. Keep possible reuse and differing surfaces open. S074 is about 174 m from CV-West.
- **Other LP codes.** Row 40 LP-2 has two bags, one material, no sampling coordinates, a reworking flag and a first-day description for 24 September, five days after eruption onset. The phrase might concern local ash arrival. Row 41 LP-9 came from a vehicle on 26 October. Its reported 12.9 km differs from 6.86 km to the catalogue vent and 4.22 km to F/G. It is 8.21 km from Bonadonna LP9. Do not join these ID series by suffix.
- **South.** Elliott S2 and Fig. S3 (27 October) place LP-11 at San Nicolás, 215 m from LP66, 241 m from tray T2 and 724 m from the separate [Las Manchas log](../../tajogaite-2021/las-manchas/README.md). The photo associates the material with LP-8D. The text selects upper ash. The companion view shows collection, without a correlated basal contact. Neither the white line at about seven tape divisions nor the hook demonstrates a base.

For the last photograph see SI p. 9, native object 72 at 444 × 330 pixels and adjacent object 73. Image coordinates are from the upper left. Approximate numeral centres at rows 174, 113, 94, 71, 45 and 19 correspond to 7, 10, 11, 12, 13 and 14 divisions, with a possible hook at row 272. The distinctive marking at 12 suggests feet and inches. A straight-tape perspective model `y = (a + b z)/(1 + c z)` fitted by linear least squares after multiplying through by the denominator, including leave-one-mark-out checks, places the apparent upper break at row 64–68 near 12.1–12.3 divisions. That is roughly 31 cm **if inches** or 12 cm **if centimetres** along the tape from an assumed zero. Dropping the hook shifts its inferred row by about 9 px. Tick identification, tilt, perspective, surface, unit and base uncertainties dominate. No primary thickness or lower bound follows.

## Icelandic records and duplicate checks

Hornby S1 rows 34–35 use Excel format 16 with hidden year. The serials resolve to 15 April and 22 May **2021**. The separate year column reports 2010 and 2011 respectively, and the first note explicitly dates sampling to 2010. Use column J for eruption year, leaving the hidden-year discrepancy visible. The links are conditional.

- Eyjafjallajökull #2 at Mýrdalssandur has 40 km in the workbook. Its citation, [Gislason et al. (2011)](https://doi.org/10.1073/pnas.1015053108), reports about **2 mm** of fresh ash on the ground at 12:30 GMT on 15 April, about **55 km east** of the crater. This covers the preceding hours and lacks a unique location. Their 27 April sheet catch about 10 km northwest has no thickness. Elliott's two 14–15 May specimens came from a high-volume sampler at Stórhöfði, 118 m above sea level.
- Grímsvötn #11 has a distance of 80 km. [Olsson et al. (2013)](https://doi.org/10.1016/j.gca.2013.09.009) Fig. 1 and BET Table S2 show #1–8. Neither #4 at 81.17 km nor #5 at 79.42 km can be assigned by distance alone.
- The [Dugmore census](../../grimsvotn-2011/dugmore-census.csv) covers 21 Eyjafjallajökull and 73 positioned Grímsvötn records plus one unlocated Grímsvötn plot. Check both transect ends and retain the corrected axis order in S4. The Eyjafjallajökull sites are at least 40.71 km from the filter location. Distances to the corresponding F/G reference span 6.86–7.26 km and 48.02–53.39 km respectively. These are approximate geographic checks against later preserved strata, insufficient to resolve the earlier specimen identities.

## Replay

Use the [driver](../../../../benchmarks/st_vincent_specimens.py) and [tests](../../../../tests/test_st_vincent_specimens.py) from the repository root. The first two commands verify compact records offline. The last rechecks all 16 public sources in a separate cache, including raw XLSX cells and Poppler `pdftotext -layout` (tested with 25.03.0). Reuse the cache without `--fetch`. The script requires binary hashes for publications and tables. Four dynamic web pages or metadata records retain original hashes and also have explicit content checks. Byte changes to those four are announced. No upstream files are written into Git. Add `--write` only for intentional reconstruction of both derived JSON files.

```sh
.venv/bin/python -m benchmarks.st_vincent_specimens
.venv/bin/python -m pytest -q tests/test_st_vincent_specimens.py
.venv/bin/python -m benchmarks.st_vincent_specimens --cache "$(mktemp -d)" --fetch
```
