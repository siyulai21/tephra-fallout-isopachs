# Deception Island, 21–22 February 1969

**Mount Pond, South Shetland Islands, Antarctica.** [Baker & Roobol, chapter IV of BAS Scientific Report 78 (1975), pp. 38–51](https://nora.nerc.ac.uk/id/eprint/509208/) supply 44 thicknesses, one minimum and two ceilings at **47 sites**. Use the whole primary fallout at each site. The main coarse lapilli and the later fine ash travelled in different directions. The station map integrates them wherever they overlap. It cannot resolve two separate thickness fields.

[Reported CSV](../../inputs/deception-island-1969-reported.csv) · [Fitting CSV](../../inputs/deception-island-1969-fitting.csv) · [Phase table](../../inputs/deception-island-1969-phases.csv) · [Source and input hashes](provenance.json)

## What fell and what survived

- Five BAS observers saw successive columns above Pendulum Cove and farther southeast on 21 February. Ice-coated lapilli, warm lapilli and successive showers continued into ash and snow. The March 10–22 field party mapped the aftermath. The fissures cut the ice over Mount Pond. This was a new eruption, separate from the [1967 Telefon Bay vents](../deception-island-1967/README.md) and the 1970 activity.
- The main fall spread predominantly south. On p. 50 the investigators identify a second, black ash unit coating earlier cinders and extending southwest towards the opposite shore. They suggest fissure C as the late source. See the bimodal distribution at B.605.1 in Fig. 27 and the sorting pattern in Fig. 28. The late-ash boundary in Fig. 25 gives extent alone. Neither grain size, sorting nor position inside that line quantifies the two contributions. Record one **ALL** package per section. There are no disjoint phase measurements to add or map separately.
- On pp. 43–45 the authors describe water-laid red and black ash and lapilli **below** airfall, scoured ground, knolls missed by the flood and local later mud **above** fall. Stippling shows the flood footprint. On p. 49 they report preferentially measuring sites that escaped it. I infer whole local cover at the 44 unqualified readings and the two ceilings from that selection, the post-event timing and the explicit airfall target. This is a field judgment. The authors do not document both contacts at each point. I treat P04 (70+) as partial. I challenge the affected corridor separately below.
- Exclude bomb dimensions, clasts spread by water, cone fill and the tens of metres of debris near the vents (pp. 40–47). The roughly six inches in front of the aircraft hangar on 23 February describe debris in a flood-damaged area without a separated airfall measurement. The Chilean base description on p. 45 includes earlier deposits. The chemical samples in Table V are bombs. None supplies another fall section.

## Reading the map

[Original Fig. 25, p. 46](https://nora.nerc.ac.uk/id/eprint/509208/1/The%20geology%20of%20the%20South%20Shetland%20Islands%20-%20V%20-%20volcanic%20evolution%20of%20Deception%20Island%20-%20BAS%20Scientific%20Report%2078.pdf#page=47) · [Numbered station locator](stations.png) · [Ledger and close-ups for every candidate](stations.csv)

No station table or individual logs accompany the survey. I swept the full panel from Pendulum Cove to the outer coast and around the western shore. Small regularly spaced dots denote washed ground. Larger isolated spots beside upright numerals locate measurements in cm. Thin contours mark elevation. Small numerals along broken lines label isopachs. I took no thicknesses from those lines. The authors give no station count. The 48 candidate marks include X01, a dot south of Crater Lake with no legible value. The separate 1 cm reading W02 is on the Port Foster shore.

On 30 December 2026 I reread shuffled 156 × 102 pixel neighbourhoods at twice size before comparing with the first pass. This is a self-check. The only numerical discrepancy was S02, first read as 6. At sixfold enlargement the digit has two closed loops like B03. Use **8 cm**, with the first reading tested separately. P08 has a full-size 20 beside a dot on a dash, also located in the clast survey. B01 and B02 are separate 8 cm sites straddling the printed B. The closest pair, E08 and E09, is 133 m apart with separate dots in both surveys. At Baily Head (E02) the authors saw lapilli spaced about 2 m apart and no continuous bed. Keep the printed <1 cm only as an upper bound on local cover. The 3.5 cm on p. 50 measures fragments. E01 has its own <1. P04 retains its minimum in both evidence tables. Only the historical fitting view projects that minimum to the endpoint.

The numbered locator uses scan axes. The source and detail links open the original at NORA. If a viewer ignores zoom fragments, use the pixel columns. Reproduction rights for the scans and crops were not established. Keep those local. The input is the NORA PDF *The geology of the South Shetland Islands - V - volcanic evolution of Deception Island - BAS Scientific Report 78.pdf*, PDF pages 47, 48 and 50. Each page is 593 × 842 points, unrotated. Use the largest embedded image at its native 3296 × 4677 pixels with PyMuPDF, no rescaling or crop. Coordinates run right and down from the upper left, first pixel centred at (0.5, 0.5). Picks are rounded to pixels. One pixel spans about 6.3 m and a 10–11 pixel station spans about 65 m. The original datum is unspecified. Read the graticule as geographic degrees on WGS84 for comparison. Six decimals enable replay only.

### Registration and checks

In the table, X lists the frame sides and Y the top and bottom. Read the top and bottom longitude ticks west to east at 60°45′, 40′, 35′, 30′ W. The last column gives left and right heights at 62°55′ and 63°00′ S.

| Fig. | X | Y | Top x | Bottom x | Left and right y |
|---|---|---|---|---|---|
|25|732 3018|1369 4021|869 1542.5 2214.5 2887|864 1533.5 2201 2871.5|1957.5 1963 3430.5 3436|
|26|358 2644|1285 3934|485.5 1158 1830.5 2503|506.5 1175.5 1843.5 2514|1882.5 1865.5 3355.5 3336|
|28|344 2630|1179 3828|477.5 1150.5 1823 2496|484.5 1154.5 1823 2494|1771.5 1764.5 3243 3236|

Interpolate the longitude ticks in y to accommodate scan skew, then regress tick index on x. Interpolate the latitude lines in x. To replay from the repository root, run the following with Python and NumPy.

```python
import csv
from pathlib import Path
import numpy as np

base = Path("data/audits/deception-island-1969")
def locate(x, y):
    u, v = (x-732)/2286, (y-1369)/2652
    top = np.array([869,1542.5,2214.5,2887])
    bottom = np.array([864,1533.5,2201,2871.5])
    m, b = np.polyfit((1-v)*top + v*bottom, range(4), 1)
    return -60.75 + (m*x+b)/12, -62-55/60-(y-1957.5-5.5*u)/(1473*12)

with (base / "stations.csv").open() as f:
    marks = list(csv.DictReader(f))
with Path("data/inputs/deception-island-1969-reported.csv").open() as f:
    sites = {r["EvidenceID"]:r for r in csv.DictReader(f)}
assert len(marks) == 48 and len(sites) == 47
for mark in marks:
    lon, lat = locate(float(mark["Fig25_X"]), float(mark["Fig25_Y"]))
    assert [f"{lon:.6f}", f"{lat:.6f}"] == [mark["Lon"], mark["Lat"]]
    if mark["Mark"] == "X01":
        assert not mark["EvidenceID"] and not mark["Label_cm"]
        continue
    r = sites.pop(mark["Mark"])
    label = mark["Label_cm"].replace("·", ".")
    kind = "lower_limit" if label.endswith("+") else "upper_limit" if label.startswith("<") else "measurement"
    assert r["Kind"] == kind and (r["Thickness"] or r["Limit_cm"]) == label.strip("<+")
    assert (r["Lon"], r["Lat"]) == (mark["Lon"], mark["Lat"])
assert not sites
```

P04 at (2133, 2532) gives −60.592777°, −62.948978°. Inverting all ledger locations back onto the original checked the marks to within 0.01 pixel of the picks. Maximum fitted longitude residuals are 6.3, 5.7 and 5.4 m in panel order. Latitudes are exact by construction. Fitting just the two outer longitudes predicts the two interior ticks on both edges within 9 m on each panel. Fig. 25’s independent 5 km scale from (837, 3930) to (1630, 3930) gives 5.000 km. W07 and S02–S09 extend below the southern latitude ticks by up to 1.8 km. The other readings are bracketed.

For 45 corresponding localities on Fig. 26, independently registering the clast-size dots gives a median separation of 33 m, maximum 69 m at P03. B06 and S05 have no secure counterpart. This checks transfers on related base maps. It cannot establish external datum accuracy. Keep only Fig. 25 positions and quantities, with no addition or averaging across figures.

### Fissure reference

Use the E crater group above Pendulum Cove, Fig. 25 (2200, 2420), **−60.584522°, −62.942632°**. The fissure sketch in Fig. 24 and pp. 42–43 identify the main active part independently of the isopachs. The model uses this single proxy across the event. C at (2330, 2660) is about 1.72 km away. Check the choice against the distances from the principal vent in Fig. 27 using sample positions on Fig. 28.

| BAS sample | Fig. 28 x, y | Printed km | Calculated km |
|---|---|---:|---:|
| B.570.1 | 1753, 2258 | 0.4 | 0.43 |
| B.584.1 | 1658, 2390 | 1.2 | 1.43 |
| B.556.1 | 1882, 2757 | 3.4 | 3.38 |
| B.581.1 | 1944, 2886 | 4.3 | 4.25 |
| B.575.1 | 2011, 2927 | 4.7 | 4.60 |
| B.577.1 | 2197, 3002 | 5.5 | 5.47 |
| B.576.1 | 2310, 3076 | 6.3 | 6.22 |
| B.605.1 | 1532, 3184 | 6.3 | 6.30 |
| B.604.1 | 1747, 3222 | 6.2 | 6.30 |

## Search record

I searched by Deception Island, Isla Decepción, Mount Pond, Caleta Péndulo, Bahía Balleneros, Port Foster, Rancho/Baily Head, Kroner Lake, B.581.1 and B.575.1. English and Spanish searches covered fallout, thicknesses, logs, isopacas, espesores, perfiles and cenizas, and receiving records on Livingston, King George, James Ross and the Bransfield Strait. I also checked Portuguese and Russian terms for ash in lakes, bogs, marine cruises, ice cores and boreholes. Sources included Crossref, NORA, the Chilean Antarctic repository, the paper collection and available archive records. OpenAlex search was rate limited and some DataCite queries timed out.

- [Baker et al. (1969)](https://nora.nerc.ac.uk/id/eprint/526516/), the [Polar Record account](https://nora.nerc.ac.uk/id/eprint/526514/) and [Smellie (2002)](https://nora.nerc.ac.uk/id/eprint/17425/) were catalogue or abstract leads only. [BAS GEOMAP 6, Fig. 6.1 and ch. 7](https://nora.nerc.ac.uk/id/eprint/17439/) and [Pedrazzi et al. (2018), Fig. 5 and 1969 discussion](https://doi.org/10.1007/s00445-017-1186-9) trace back to the same survey. Their maps give no second inventory.
- [González-Ferrán and coauthors, p. 8](https://repositorioantartica.umag.cl/handle/123456789/687) describe fissure depths in the 1969 account. [Covarrubias et al. (1990)](https://repositorioantartica.umag.cl/handle/20.500.11894/791) discuss recolonization. [Collins (1969), pp. 79–81, 90–91](https://nora.nerc.ac.uk/id/eprint/526598/) describes coarse lapilli and says no fine ash. His vegetation fieldwork ended on 9 January. The numerical burial observations concern the earlier eruption. For February I give more weight to the subsequent field account of a separate coating and its grain-size evidence.
- [Gallardo & Castillo](https://repositorioantartica.umag.cl/handle/20.500.11894/273) sampled Port Foster in December **1967**. Their 30 cm minimum predates this eruption. [DecTephra, Table 1 and §4](https://doi.org/10.1016/j.jvolgeores.2022.107516) links Livingston TPH1 to 1970. The [James Ross ice-core marker](https://doi.org/10.1029/2011JD016147) is 1967. The six-core [Scotia Sea to Jane Basin correlation](https://doi.org/10.1594/PANGAEA.671682) is about 10,670 radiocarbon years old. I found no measured 1969 bed tied to a specific hole. No drill position was imported. Reopen for BAS notebooks, separated ash logs or dated Port Foster cores with direct fall distinguished from flood sediment.

## Tests fixed before fitting

[Design and held-out evidence](design.json) records the splits, thresholds and groups. Leave each station and each listed group out in turn. Shift the survey 100 m in each cardinal direction relative to E. Test the two outer longitude ticks with the left latitude ticks throughout, the centre of C, the midpoint and two positions on E (2186, 2406 and 2216, 2446). Test the nearby A and B base squares (1239, 3056 and 2321, 3083) instead of their adjacent shore dots at W01 and B02 respectively, and the first S02 reading. Treat the flood corridor as minima or partial, the high P03/P05/P06 sites, B01–03 or the W sector as minima separately, and mark the ceilings partial as a stress test. Keep the original section positions as common prediction targets. These full-data comparisons assess interpretation and leverage. Reserve geographic scoring for the registered evidence.

## Geological assessment

The [whole-section fit](../../../eruptions/deception-island-1969/README.md) gives **0.007325 km³** of bulk fall. The mapped core contributes 0.006136 km³. The segmented exponential below 1.19 cm adds 0.001188 km³ (16.2%). The extended perimeter screen found enough thinner and thicker observations to extend the fitted band to this level. Numerical integration agrees within 0.000000002 km³. Neither check establishes what fell at sea. The result is **63% below** the survey estimate of 0.020 km³ for fallout (p. 46). Keep the separate 0.01 km³ in the vents outside this comparison.

The seven nested contours at 1, 2, 4, 8, 16, 32 and 64 cm enclose 44, 42, 27, 16, 10, 6 and 2 of 47 stations. The outer line covers 93.6%, leaving W01, W02 and E02 outside. The 1 and 2 cm lines reach about 12.75 and 9.37 km nearly due south, beyond the coastal observations. The inner 64 cm line reaches about 1.24 km just west of south. The broad southerly lobe agrees with the coarse fall. A single surface cannot assign the western shoulder to a particular shower. Treat the offshore closure and the unsampled northern flank as extrapolations.

At P04 the fit gives 90.1 cm against a minimum of 70 cm. At Baily Head it gives 0.23 cm, consistent with the ceiling. At E01 on Mount Pond it gives **4.09 cm against <1 cm**. Retain this discrepancy. On the segmented map, mean absolute natural-log distance for held-out measurements is 0.757 in spatial blocks (44/44) and 0.290 in the outer quarter (12/12). Spatial errors against the bounds are 1.910 for the one minimum and 1.144 for the two ceilings. These small groups and the measured sites test different constraints. All scores are development comparisons.

### How much the interpretation matters

[All 79 scenarios](sensitivity.csv) include the registered fit. The reach columns give maximum radial distance from the trial vent. The largest factor compares predictions in either direction at the same original locations, including omitted sites. Flags mark changes above 20% in volume or either reach, or at least twofold in a prediction. Joint volume is blank throughout because the two falls cannot be separated.

- **Survey coverage dominates.** Without the seven western observations, volume rises 83% to 0.013428 km³. The tail alone reaches 0.004721 km³, the 1 and 2 cm lines reach 17.48 and 14.11 km, and the W01 prediction changes by a factor of 16.3. Treating the seven as minima gives 0.010474 km³, a 12.03 km reach at 2 cm and a factor of 7.8 at W01. Fig. 25 reports total airfall there even though fine ash is conspicuous.
- **Proximal coverage affects direction and thickness.** Removing P01–P06 gives 0.004903 km³ and changes P02 by a factor of 7.4. Removing the entire P transect sends the outer lines to 18.18 and 12.95 km and changes P04 by a factor of 10.1. Removing the close pairs or the eastern cluster changes P01 or E02 by factors of 2.5 and 4.6 respectively.
- **Water damage matters if widespread.** Omitting the 12 possible flood-corridor readings gives 0.006568 km³. Keeping their bed thicknesses but marking the sections partial gives 0.010103 km³. Treating the beds themselves as minima gives 0.012697 km³ and changes P08 by a factor of 3.3. The survey's selection of surviving sites supports the registered interpretation. The flood footprint alone cannot establish erosion at every point.
- **Vent choice matters locally.** Moving the origin to C gives 0.007091 km³, but shortens the 1 and 2 cm reaches to 9.41 and 7.17 km. E02 changes by a factor of 7.0 at C and 2.5 at the midpoint. Neither alternative resolves the two sources.
- **Individual marks have less influence.** Deleting one site at a time gives 0.006532–0.007601 km³, with the extremes at P04 and P01. The largest prediction factor is 1.65 on omitting E01. No single deletion, registration change, base-square substitution or 100 m shift crosses a threshold. Reading S02 as 6 cm gives 0.007294 km³.

These tests leave the principal observations and vent unchanged. None recovers the historical volume. Offshore measurements and confirmation of the surviving beds near Pendulum Cove would help distinguish incomplete sampling from a difference in reconstruction.
