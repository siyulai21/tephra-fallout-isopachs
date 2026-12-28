# Two candidate Y-5 horizons in the southern Aegean

[Field readings](aegean398.csv) · [Sources and edition](aegean398-provenance.json) · [Reconstruction](../../../../eruptions/campanian-ignimbrite/README.md)

**U1599A preserves 12 cm of ash. U1598A supplies only a conditional 24 cm ceiling.** The holes are 60.62 km apart along a west–east transect. The correlation to Campanian Ignimbrite (CI) and the inference of fallout settling through water are interpretations here. The shipboard reports log lithology and Pank et al. supply glass analyses. Neither alone establishes the eruption. Neither bed separates Plinian from co-ignimbrite ash.

## Why consider CI?

Compare [Pank et al. (2026), sampling and analytical methods](https://doi.org/10.14379/iodp.proc.398.206.2026) and the [analytical workbook](https://doi.org/10.14379/iodp.proc.398.206supp.2026) with [Kutterolf et al. (2021), Table 1, §6.3.7 and Figs. 7 and 9](https://doi.org/10.1029/2021GC010010). Their CA8 correlation rests on distinctive trachyphonolite, high Zr and age. The 14 POS513 occurrences span 3–14 cm. Check individual [glass means in S3](https://doi.org/10.1594/PANGAEA.937662) separately from [positions and bed dimensions](https://doi.org/10.1594/PANGAEA.937486).

Use normalized oxide wt% in workbook columns V, N and T and ratios of mean concentrations AK/AM, AH/AI and AM/AR. These ratios can differ from means of individual shard ratios.

| Reference or mean | K₂O | SiO₂ | CaO | Ba/Ce | Zr/Nb | Ce/Gd |
|---|---:|---:|---:|---:|---:|---:|
| CA8, Table 1 | 6.7–8.0 | 61.1–67.3 | 1.9–2.1 | 0.07–0.12 | 4.7–5.9 | 20.8–23.0 |
| S11 row 144, 2H-2 at 142–144 cm | 7.95 | 61.30 | 1.94 | 0.055 | 5.51 | 21.00 |
| S13 row 244, 3H-4 at 2–11 cm | 7.57 | 61.67 | 2.17 | 0.070 | 5.67 | 20.58 |

- S11 rows 125–143 give 19 major analyses and five trace analyses. Mean Zr is 669 ppm. Ba/Ce lies below the published range. K₂O extends to 9.73 wt%, so the mean hides variation.
- S13 rows 226–243 give 18 major and five trace analyses. Mean Zr is 652 ppm. CaO is slightly high and Ce/Gd slightly low. Row 241 has only 2.10 wt% K₂O. Row 245 repeats the mean label but its values describe dispersion. The separately listed row 246 has 78.2 wt% silica. The sample contains foreign glass. Do not assign a second bed or convert shard counts to ash thickness.
- The candidates lie below Firiplaka-like CA7 glass at 2H-2, 103–104 and 121–123 cm in U1598A and the [resolved CA7 bed](../../milos-firiplaka/README.md) at 3H-3, 102–109 cm in the eastern hole. The order favors CA8 over the younger Y-3 if intact. Adjacent samples at U1598A 2H-3, 121–122 and U1599A 3H-4, 15–17 have mean K₂O near 2 and 2.8 wt%. Neither hole gives a direct date at the proposed CI horizon. Reworking, a different alkaline eruption or admixture remain possible. The evidence for a continuous local layer is stronger at U1599A.

## Stations, disturbance and contacts

Use the A holes from Table T1 in each site report. Divide decimal minutes by 60. Distances below use WGS84 and the registered vent. The [methods key, Fig. F6](https://doi.org/10.14379/iodp.proc.398.102.2024) distinguishes pink ash from purple tuffaceous sediment and pod symbols. Read lithology contacts against the core scale, independent of sample length. To repeat the readings, use PDF points from the top left and inspect the full-width lithology clipping rectangles at x = 203.64–241.38 with PyMuPDF `get_drawings(extended=True)`. The scale is about 49.44 points per metre. Duplicate clipping paths outline the same bed.

[Jutzeler et al. (2025), Table T1](https://doi.org/10.14379/iodp.proc.398.203.2025) and [Disturbance.xlsx, rows 359 and 374](https://doi.org/10.14379/iodp.proc.398.203supp.2025) identify fall-in at the tops of the respective drives, 2H-1 at 0–7 cm and 3H-1 at 0–22 cm. Neither extends into the target section. Whole-drive recovery was 9.61/9.5 m and 8.65/9.5 m respectively. Do not scale bed widths by drive recovery.

### U1598A

[Kutterolf et al. (2024)](https://doi.org/10.14379/iodp.proc.398.112.2024) give 36°18.2937′ N, 25°7.7115′ E, 1,080.26 km from the vent at 114.17°. The nearest survey record, POS513-9, is 5.73 km away and logs 4 cm.

[Core 2H, page 2](https://publications.iodp.org/proceedings/398/EXP_REPT/CORES/CORU1598.PDF#page=2) shows section 2 at y = 274.20–347.88. Calcareous mud encloses tuffaceous mud from y = 336.06 to 345.42 and a blank sampled interval to 347.88. Mud resumes in section 3. The sampled glass sits at the base of the mixed material. Assign all 18.93 cm of mixed host **and** the adjacent 4.98 cm gap to the possible package, rounded outward to 24 cm. A thinner cap would require a secure basal contact or measured ash fraction. The host sequence appears locally complete across the cut, with an unobserved interior interval. This bound assumes all primary ash remains in the package without net thinning or compaction. Dilution could account for most of the thickness. Loss across the cut or beyond the enclosing mud could invalidate the bound.

### U1599A

[Druitt et al. (2024)](https://doi.org/10.14379/iodp.proc.398.113.2024) give 36°26.9592′ N, 25°46.8005′ E, 1,122.80 km from the vent at 111.91°. POS513-30, 17.58 km away, logs 11 cm.

[Core 3H, page 3](https://publications.iodp.org/proceedings/398/EXP_REPT/CORES/CORU1599.PDF#page=3) shows ash at y = 423.60–429.48. This gives 11.89 cm, rounded to 12 cm, starting at section 4, directly beneath tuffaceous ooze at the end of section 3. Ooze resumes below. Exclude the adjacent pods and mixed ooze. Both surrounding sediments occur in one drive. The cut lies at the upper boundary and could conceal disturbance. Use this as a complete local sheet, conditional on the cut preserving the contact and on limited admixture or focusing. The 9 cm analytical window lies inside it.

## Other leads and influence

Screened S3–S16 for alkaline glass, including normalized mean K₂O above 5.7 wt%. The [U1591 logs, pp. 2 and 12](https://publications.iodp.org/proceedings/398/EXP_REPT/CORES/CORU1591.PDF) give mixed host and pods at the A and B candidates. A, 2H-2, 70–71 cm lacks trace confirmation. B, 1H-5, 80–82 cm has mean Sr 205 ppm and Ba/Ce 1.29, far from the comparison. [U1600B, p. 15](https://publications.iodp.org/proceedings/398/EXP_REPT/CORES/CORU1600.PDF#page=15), 2F-1, 3–5 cm lacks a separable CI bed and trace confirmation. Deeper U1599A 8H-6, 32–33 cm has Zr/Nb near 8.6 and 10F-1, 39–41 cm has atypical silica and CaO. None adds a secure thickness or host envelope. Further priorities are direct contact logs across the section cuts, independent dates, Italian reference glasses and tests for redeposition.

Refit the source survey at 1,440 bearings and 385 radii with the same segmented tail. Both stations give 417.65 km³ against 413.51 without either. Omit U1598A alone for 417.50. Using 19 or 48 cm ceilings gives 417.64 and 417.65. Omit U1599A alone for 413.66, nearly identical to treating its 12 cm as a ceiling. Varying that bed from 10 to 14 cm gives 417.26–417.97. These reduced-resolution checks describe sensitivity of the survey. The whole-section single and joint fits are reported separately.

## Location archive, 28 December 2026 UTC

The [CI findspot archive](https://doi.org/10.5281/zenodo.25294460), version 1.0.1 (ZIP SHA-256 d1c83728ce2abb3109f3062c4609ac2c409ba9eb679e697dda9a08622c6b9bd4), packages surveyed and representative locations. The underlying [CSV](https://github.com/Research-Squirrel-Engineers/campanian-ignimbrite-geo/blob/e09fe2f11ae27713e2b82414ec1fd5d4944192d7/csv/cifindspots_part_full.csv) SHA-256 e712f91af1f92473216328940c81c17aa217ad53c1b78acfe183ed4407659fea has 74 rows with reference and geometry metadata, with no primary-bed thickness field. The screen used names and planar distances to locate candidates for manual checking. Examples of existing cave matches are 5 = ITA-CASTELCIVITA, 43 = BG-TEMNATA, 44 = BG-TOPLITSA and 65 = HF-T441. Keep the anonymous Libia1 and the latter cave distinct. Regional points such as 55, 58 and 64 cannot define a section. Leads for a fresh literature review include 56, Bratul Borcea, and 61 and 63, Kisiljevo and Titel, which require proof of a local Y-5 deposit and contacts. The [Black Sea chronology](https://doi.org/10.1594/PANGAEA.919427) already has a station review. No new quantitative observation from the graph, age ties or archived IODP geochemistry.
