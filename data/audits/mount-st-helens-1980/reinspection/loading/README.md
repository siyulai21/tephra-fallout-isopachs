# Can the digital loadings recover the Montana calibration?

[Source record](../../../../sources/mount-st-helens-1980/reinspection/loading/README.md) · [All stations](sites.csv) · [Coefficient tests](coefficients.csv) · [Source hashes](provenance.json) · [Code](../../../../../benchmarks/helens_loading.py) · [Matched fits](../SENSITIVITY.md)

**The printed columns alone cannot recover a unique calibration.** There is direct evidence for one shared conversion along the Missoula traverse. A single coefficient cannot reproduce all the digital loadings under ordinary nearest-digit rounding, even when the thickness column is ignored. The result depends on the allowed rounding. More generous tolerances restore compatibility. Retain the reported thicknesses, preserve the shared dependency and exclude the two load columns from independent fitting.

## The field procedure and the later table

Sarna-Wojcicki et al. describe comparing the average of **three uncompacted thicknesses** at Missoula with the average associated mass per area, then applying that ratio at other points on the traverse ([PP 1250, pp. 582](../../../../sources/mount-st-helens-1980/reinspection/loading/pp1250-p582.png)–[583](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png)). The earlier [OFR 80-1078](../../../../sources/mount-st-helens-1980/USGS-OFR-80-1078.pdf) gives a mean thickness of 3.2 mm, consistent with TB1. The [density discussion on p. 584](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p584.png) gives 0.11 g/cm³ and emphasizes error in a very thin deposit. That is a local average. It need not be numerically identical to a coefficient reconstructed from later tabulations.

In the [digital station file](../../../../sources/mount-st-helens-1980/MSH80_location-thickness.txt), the 33 TB rows give a printed density of 0.1 g/cm³. TBUNKNOWN lies well east of the north–south line. The text reports isolated observations farther east. Its geographic separation and unknown suffix preclude assigning it to the conversion procedure on the basis of the prefix alone. The incompatibility below occurs within the numbered traverse even if both TB1 and TBUNKNOWN are set aside.

The archive contains 235 station rows. We can check 169 positive thicknesses with accompanying density, variable and fixed loadings. Eleven other positives lack density. The five transect zeros, two absent thicknesses and 48 ZERO controls are tabulated separately. All 169 fixed loads agree with 0.45 times the reported thickness to within 0.05 kg/m². Every individual row also admits a variable density within half a digit of its printed number. That result changes when requiring a *common* coefficient.

## Which sites are on the mapped line?

[Durant et al. (2009)](https://doi.org/10.1029/2008JB005756), §3.1 and Table 5, identify a **19–21 May** Bateridge transect from Rose Crossing to Butte South. The investigators describe recovering original field maps, digitizing sites and consulting available notebooks. Their approximate overall survey reach of 630 km is shorter than the [746 km to TBUNKNOWN](../field-sites.csv). Their Fig. 1 plots selected grain-size samples, including BATE34. It does not show all thickness sites and stops west of Butte. The named endpoint and the digitized point's [1.29 km separation from the Butte place reference](montana.json) support retention of this 1 mm entry. TB1 lies about 0.99 km from the Missoula reference. Neither town centroid establishes an actual collection point.

![Order of Montana observation symbols on the two thickness and two loading maps](montana.png)

The [four plates](../../../../sources/mount-st-helens-1980/reinspection/wood/plates.csv) contain 32, 32, 32 and 31 [marks](../../../../sources/mount-st-helens-1980/reinspection/loading/montana-marks.csv) on the Missoula line. Their dots and circles are distinct from town squares. The early plates end before Butte. The later ones show the town with no separate observation circle there. TBUNKNOWN is **120.06 km** from even the nearest numbered TB row, TB34. The [1981 account](../../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) also mentions isolated reports to the east and southeast.

The [order check](montana-order.csv) assigns one row per mark in descending latitude. For each plate consider every possible omission of one or two of the 33 TB rows. Fit a free rotation, translation and common scale from the pixels to a local plane centered at Missoula with coordinates given by geodesic range and azimuth. Compare each fitted point to its assigned position by WGS84 geodesic distance. These are **in-sample** residuals. No measured thickness or contour enters this calculation.

| Plate | Marks | Omitted in minimum RMS match | RMS distance, km | Smallest RMS with TBUNKNOWN on the line, km |
| --- | ---: | --- | ---: | ---: |
| OFR Fig. 1 | 32 | TBUNKNOWN | 2.95 | 20.86 |
| OFR Fig. 2 | 32 | TBUNKNOWN | 2.85 | 20.98 |
| PP Fig. 336 | 32 | TBUNKNOWN | 3.14 | 20.84 |
| PP Fig. 338 | 31 | TBUNKNOWN and TB33 | 1.93 | 20.78 |

The scales at these minima differ from the map bars by less than 3%. Even here the southernmost match in the first three maps misses TB34 by 11–13 km. On Fig. 338, exchanging TB33 for TB32 or TB34 as the second omitted row gives RMS 2.05 or 2.11 km. The ordering test supports geographic separation of Butte and leaves the linkage at the south end of the traverse unresolved. It excludes neither a change in row order nor a mark that was missed or merged on the map. The four panels share observations.

Treat the generic Missoula calibration note inherited by TBUNKNOWN in the [station ledger](../localities.csv) as a **possible** dependency. No source found specifies the basis of the Butte-area thickness separately. The [full TB omission](../SENSITIVITY.md) removes both the line and this isolated observation. A change in that fit cannot be assigned to shared density uncertainty alone.

## A two-station check

Write *T* for thickness in mm, *D* for density in g/cm³ and *V*, *F* for the variable and fixed loadings in kg/m². A 1 mm layer at 1 g/cm³ weighs 1 kg/m². The arithmetic is *V* = *DT* and *F* = 0.45*T*. Allow both endpoints of rounding intervals, including ties. This gives the common-coefficient hypothesis every benefit at a rounding boundary.

| Site | T | D | V | F | Thickness allowed by F alone, mm | Density allowed by both loads and D, g/cm³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TB8 | 4.0 | 0.1 | 0.4 | 1.8 | 3.889–4.111 | 0.08514–0.11571 |
| TB12 | 2.3 | 0.1 | 0.1 | 1.0 | 2.111–2.333 | 0.05000–0.07105 |

At TB8 the lightest compatible variable load divided by the greatest thickness gives a lower bound of 0.35 × 0.45 / 1.85. At TB12 the heaviest load divided by the least thickness gives an upper bound of 0.15 × 0.45 / 0.95. They do not overlap. The result survives **any** rounding of reported thickness when both load columns share the same underlying thickness and round to the nearest tenth.

Six TB rows exclude exactly 0.1. Ten exclude 0.11, even allowing that number to stand for 0.105–0.115. These counts use the two load columns with thickness free. Fixing *T* at the printed number narrows the feasible range further. Allowing the variable load to be truncated down to a tenth leaves the inconsistency. Allowing a full digit either way on that load gives a common range of 0.07297–0.09310 g/cm³. This interval quantifies compatibility with a hypothetical tolerance. It is **not an estimate of physical bulk density**.

## All traverses and reproducible bounds

Group by source code and displayed density, separating WH_UNKNOWN. These groups are arithmetic checks. A common physical density is not required. For instance JD11 has 38.5 kg/m² over 70 mm, about 0.55 g/cm³. JD_UNKNOWN1 has 24.8 kg/m² over 42 mm, about 0.59. Each can display 0.6. The apparent precision of that shared printed value obscures the different ratios. JD, DZ20, DZ21 and TB each fail the common-coefficient test with both loadings rounded to the nearest tenth. The 0.7 g/cm³ Wood group fails when using exact printed thicknesses and passes when inferring thickness from the fixed load.

The [coefficient table](coefficients.csv) compares four assumptions at each group. Let [*a*, *b*] be the allowable thickness and [*u*, *w*] the variable-load interval.

| Mode | Thickness | Variable load |
| --- | --- | --- |
| `printed_mm` | Printed value | V ± 0.05 |
| `rounded_loads` | (F ± 0.05) / 0.45 | V ± 0.05 |
| `truncate_variable` | (F ± 0.05) / 0.45 | V to V + 0.10 |
| `loose_variable` | (F ± 0.05) / 0.45 | V ± 0.10 |

Clip negative thickness and load at zero. Intersect [*u* / *b*, *w* / *a*] with [*D* − 0.05, *D* + 0.05], omitting the upper ratio if *a* = 0. The common intersection is nonempty when the largest lower endpoint does not exceed the smallest upper endpoint. Signs use exact rational arithmetic before rounding the CSV values. The columns `exact_mm_lo`, `exact_mm_hi`, `loads_lo`, `loads_hi` in [sites.csv](sites.csv) give **density** endpoints for the first two modes. `inferred_mm_lo` and `inferred_mm_hi` give thickness endpoints for the indirect modes.

For a separate check, let *e* be the smallest symmetric tolerance on every variable load that would enable one density. Each lower ratio from site *i* must be no larger than each upper ratio from site *j*. Take the maximum over all pairs of (*Vᵢ aⱼ* − *Vⱼ bᵢ*) / (*bᵢ* + *aⱼ*), both bounds from the printed density at every site and zero. This gives 0.06964 kg/m² for TB when *F* can round and 0.08254 when *T* is fixed. Both exceed 0.05. JD requires about 1.00 kg/m² even with rounding in *F*. This rejects a particular arithmetic reconstruction of the compilation. It does not establish which numbers were independently measured, converted, rounded earlier, or revised in later transcription. Seek the original measurements and conversion worksheets before inferring more.

The [Commission metadata](../../../../sources/mount-st-helens-1980/reinspection/loading/commission.csv) would imply 6.30 × 10¹¹ kg if its 1.4 km³ and 450 kg/m³ described a single volume-weighted target. This exceeds the 1981 survey range of 4.9–5.5 × 10¹¹ kg. The footprint and the source of each number remain unresolved. Keep these separate in the [volume comparison](../VOLUME-CHECK.md#what-the-published-volumes-mean).

## Replay

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_loading --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_montana --verify --figures
python -m pytest -q tests/test_helens_loading.py
```

To check an independently retrieved copy of the archived HTML, append `--commission path/to/results.htm` to the first command. This checks its exact byte count and digest. The three field entries in the CSV are a manual transcription. The arithmetic and [geographic checks](../../../../../benchmarks/helens_montana.py) run offline without the HTML.

## Which stations share the Missoula calibration?

In [OFR 80-1078, p. 3](https://doi.org/10.3133/ofr801078), the mean of three uncompacted measurements at Missoula is 3.2 mm. Sarna-Wojcicki et al. ([PP 1250](https://doi.org/10.3133/pp1250), pp. 582–584, Fig. 336) used the ratio of that mean thickness to the corresponding mean mass per area to estimate initial thickness elsewhere along Bateridge’s traverse. [Durant et al. (2009)](https://doi.org/10.1029/2008JB005756), §3.1 and Table 5, identify the Rose Crossing–Butte South sampling on 19–21 May. This provides a method for the traverse. Assigning that method to individual digital lines still requires a station match.

The [station checks](station-links.csv) use the 32 numbered TB fixes in decreasing latitude. Match the 32 symbols on each of OFR Figs. 1 and 2 and PP Fig. 336 in order. In a Missoula-centred geodesic plane, predict each station from a similarity fit to the other 31. Repeat with each remaining control omitted in turn. A trial passes only when all three residuals are below half the target’s distance to the closest other numbered fix. The three maps share source data. These are registration checks, not independent depth measurements. The 31-symbol Fig. 338 cannot identify the missing southern station unambiguously.

* The three `km_*` columns give the first prediction errors, `worst_km` the maximum over all trials and maps. Compare unrounded distances. TB4, TB6–15 and TB17–30 pass all 32 trials. Flag their 25 values as **probable mass-derived estimates** in the phase references. TB1 also passes, lies 0.993 km from the Missoula reference and matches 3.2 mm. Treat it separately as a possible calibration summary. No individual surface can be identified.
* TB5 passes 12 times, TB16 30 and TB32 31. TB31, TB33 and TB34 never pass. Leave their references and the separate Butte-area TBUNKNOWN unchanged. A failure can reflect plate distortion or crowding.
* Keep every original MM value and use no density multiplier. For example, [Eychenne et al. (2015)](https://research-information.bris.ac.uk/ws/files/44261542/Eychenne_et_al_JGR.pdf), §§3.2, 5.1, 5.3 and Table 2, give 0.14 kg/m² for BATE 12. Dividing by TB12’s 2.3 mm implies 0.061 g/cm³, well below the approximate Missoula mean of 0.11. The printed loadings cannot recover the underlying calculation at every site. The mixed particle evidence applies to that sample alone. A single pale bed (PP p. 587) does not resolve the eruptive pulses elsewhere.

Reproduce with `python -m benchmarks.helens_montana --verify`. The links qualify measurement method only. No mass, sampling position, completeness, pulse or thickness changed.
