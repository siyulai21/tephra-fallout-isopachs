# Mount Fuji Hōei Unit A field audit

The [full-sequence model](../vent-locations.md#fuji-hōei) now uses the mapped Hōei No. 1 crater. This page records the earlier opening-fall survey.

**Original 4 cm edition.** For the current data, see the [Speedway correction](speedway/README.md). It supersedes one reading in the survey documented here. The original files remain available for replay.

The **69 fitted localities** record the opening pale Plinian pumice on **16 December 1707**. Unit A lasted about 1.5 hours and forms the basal part of Ho-I. The VEI 5 classification belongs to the full eruption. A model volume for A excludes the upper Ho-I pumice (B), the later explosive phases C–Q, and redistributed deposits. The 101 whole-sequence stations reported by Magill et al. cover a different target. [Field sources and search](../../sources/fuji-1707/README.md) · [Reported readings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-1707-unit-a-reported.csv) · [Fitting data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-1707-unit-a-fitting.csv)

## Reconciliation

Miyaji et al. Supplement 2 has 96 stations. The audit reads every placemark in each of the 16 point files and checks the locality, longitude, latitude and two copies of the printed label. A missing Unit J point file, grouped sublayers repeated across files and blanks make automatic whole-section sums unsafe. The native Unit A table gives 69 positive numbers, seven plus marks, twelve zeros and eight blanks. Each positive number has a distinct coordinate. IDs such as `HO-A-040` retain the publisher's loc-id, including numbering gaps. KML coordinates are WGS84 longitude then latitude. The five printed decimal places preserve the original entries without establishing survey accuracy.

[All locality decisions and nearest measured neighbours](localities.csv) · [All 1,536 placemark labels](layer-table.csv) · [Archive locations](archive-sites.json) · [Unit check by station](unit-check.csv)

## Why the Unit A numbers represent centimetres

The repeated KML suffix is literally `kg/m^2`. Using it as written would shrink most thicknesses by a factor of ten. The earlier Miyaji Ho-Ia field map reports centimetres. The later Unit A plot in Miyaji et al. shows the same proximal 60 and 50 numerals as the point table. Magill et al. describe converting the measured thicknesses with a density of 1,000 kg/m³. Their text identifies a proximal 600 kg/m², equivalent to 60 cm, and 5 kg/m² at the Bōsō Peninsula, equivalent to 0.5 cm. These match the two KML numerals, 60 and 0.5.

The [replay](../../../benchmarks/fuji_airfall.py) checks this interpretation over the entire survey. It projects the positive stations in source order into WGS84 UTM 54N. The map command in Magill electronic supplement 1 uses eastings of 293,000–491,000 m and northings of 3,861,000–4,018,000 m, with plot dimensions 2.5 by 1.9929625982 inches at 300 units per inch. All 69 station centres reproduce the integer drawing commands. The plotted abscissa is the **measured** loading. For KML numeral *t* in centimetres the expected position is round(300 × 1.9929625982 × 10*t* / 650). For example, loc-id 1 yields 230 drawing units from 25 cm, versus 23 if the suffix is read literally. The measurement command is at 230. This check uses neither simulation ordinates nor inverted contours.

At 67 sites the cm prediction agrees to the plotter's rounding while the literal kg/m² prediction fails. The two remaining sites received individual review.

| Site | Action |
|---|---|
| HO-A-028, SPEED | The primary file reports 4. The later measured-axis command at x = 32 is consistent with a value near 3.5 cm at higher precision. The principal table preserves the primary whole-centimetre value. |
| HO-A-072, Tokyo-Hongo | The KML numeral 0.02 plots at the origin under either interpretation. Magill et al. p. 4 explicitly describe approximately 2 mm of A within about 20 mm of total tephra at the University of Tokyo campus. Pages 6 and 8 give 2 kg/m². The measured point therefore uses 0.2 cm. The regional Edo total and the printed KML numeral do not replace the local account. |

## Individual field decisions

- HO-A-040, C (FJ340_MK4), is the thickest point at 60 cm. The GVP reference represents the crater group at whole-minute precision. Its distance of 1.87 km to this station differs from the approximately 3 km stated by Magill. The coordinates come from the native station file. The model uses a single source for a multi-vent eruption.
- HO-A-031 KTG01 and HO-A-033 UBN01 share a symbol centre at the plotting resolution of the later supplement. The original coordinates are 67 m apart, the locality codes differ and the beds measure 16 and 12 cm. HO-A-061 MK3 and HO-A-062 MK1 are distinct codes 76 m apart with 35 and 30 cm. Both pairs remain separate. HO-A-019 ICHIKIZUKA has 8 cm of A. The photographed multi-layer exposure adds no second section.
- The positive occurrences at 071, 073 and 077–081 are preserved as such. At 079 the closest measured site, 076, is 6.8 km away. At 073 the nearest is 71.5 km away. There is no quantified minimum mass, sampled volume, enclosing thickness or recognition threshold at these occurrences. Neither a nearby measured bed nor a town's whole-eruption total can supply such a bound.
- Zeros at 010, 024, 055–058, 063–066, 084 and 087 do not quantify detection or preservation. Later units are present at some of these sites. At 084 a B reading coexists with the A zero, just 227 m from 15 cm of A at 083. Imposing a common upper limit would create an unsupported margin.
- Hachiouji (082) and 124–130 have blank A fields. The southern sites 124–130 carry D evidence, including positive, plus and zero labels. Nothing demonstrates a search for A with a calibrated threshold. These eight archive predictions have unresolved horizons.

## Geographic support

Of the 69 points, 53 lie in the east sector, 14 in the northeast, and two in the southeast. Only two measurements lie beyond 100 km. Ichihara-saihiro (076) at 126 km has 0.5 cm, and Tokyo-Hongo (072) at 101 km has 0.2 cm. Fujisawa-oba (070) at 63.3 km has 2 cm and is the most distant observation reaching 1 cm. Kasumigaura (073) at 171 km marks the farthest reported presence. There are no measured western sectors. A continuous model isopach there extrapolates from the eastern fan.

[Counts by sector and distance](coverage.csv) · [Farthest arrival, measurement and support per thickness level](sector-support.csv) · [Source and table checksums](provenance.json)

The pre-fit sensitivity priorities are the two distal measurements, the proximal maximum and the rounded SPEED value. Their omission tests sensitivity to the observations. No alternative loading inferred from the graph enters the primary survey. Run `python -m benchmarks.fuji_airfall --verify` from the repository root to replay the full audit and verify both tables against local sources.

## Sensitivity of the opening phase

The [wrapped refits](wrapped-sensitivity.csv) sample the farthest 1 cm crossing toward Ichihara every 5 km along bearing 81.71°. The principal median map integrates to 0.244 km³ with a sampled reach of 80 km. With Hongo withheld the integral falls to 0.201 km³ and the reach to 70 km. With Ichihara withheld the corresponding values are 0.258 km³ and 85 km. Omitting the proximal maximum raises the integral to 0.287 km³ with no change at this reach resolution. Omitting SPEED or using 3.5 cm there changes the integral by less than 0.002 km³ and leaves the sampled reach at 80 km. These are separate fits under alternate field decisions. They do not describe the uncertainty interval for a single fit.

[Magill et al., Table 4](https://doi.org/10.1007/s00445-015-0967-2) gives Unit A masses of 5.0–8.5 × 10¹⁰ kg across their one- and two-segment exponential, power-law, Weibull and inversion estimates. At the study's assumed 1,000 kg/m³ this corresponds to 0.050–0.085 km³ of bulk deposit. The wrapped median integral is about 2.9 times the high end. This discrepancy is much larger than the effect of the individual field decisions above. It warrants particular caution in the unsampled sectors. The published estimates reuse the survey and provide a method comparison only.
