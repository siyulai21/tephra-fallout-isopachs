# Tambora 1815 • from reported ash to model input

**Use the [75-locality field edition](sequence/README.md) for the current fit.** The [current map](../../../eruptions/tambora/README.md) includes the 1989 phase maps, the Alas Strait logs, a western soil profile, historical accounts and marine cores. The earlier investigations below describe the supplied edition and retain their original decisions.

## Supplied edition · superseded

**The supplied survey remains available for comparison.** Its 26 points reproduce the numeric rows of a published compilation in sequence with three field differences. That match recovers likely place names. It also exposes a zero changed into a thin deposit, uncertain localities, assigned depths and marine mixtures. Several warnings were explicit in the compilation but absent from the supplied CSV.

[Supplied data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tambora-supplied-observations.csv) · [Current replacement](../../../eruptions/tambora/README.md) · [Sources and archive](../../sources/tambora-1815/README.md) · [All rows](supplied-crosswalk.csv) · [37 decisions](decisions.csv) · [25 conditional reconstructions](legacy/README.md) · [16 historical comparisons](accounts/README.md)

## Crosswalk and discrepancies

Match the 26 nonblank numeric entries **including zero** of [Kandlbauer and Sparks (2014), Table 1, p. 95](https://doi.org/10.1016/j.jvolgeores.2014.08.020) in printed order. Each supplied line number counts the header as 1. Apart from these three fields, the other 75 numbers among 26 longitude, latitude and depth triples agree. A common source is strongly supported. We cannot establish who prepared the CSV or why the changes were made.

| Supplied line | Likely identity | Supplied → printed | Consequence |
|---|---|---|---|
| 22 | T84-27 | 118.8° E → 117.8° E | 111.0 km west. Despite T83-27 in the 2014 prose, the 2013 table confirms T84-27 at 117.8° E. Both core forms lack positions. [Station evidence](marine/README.md) |
| 24 | Snellius 167 | 7.20° S → 7.82° S | 68.6 km south. Both the cruise latitude of 7°49.5′ S and the listed 110 km vent distance support the vicinity of 7.82° S. |
| 27 | Ternate | 0.01 cm → 0 cm | Neither is a measured point. No perceived dust in the Stewart account gives no quantitative observation limit. |

Lines 28–29 remain excluded pseudo-observations. The audit retains the vent and 11 nonnumeric localities as well. No historical input is inserted or corrected by the [replay](../../../benchmarks/tambora_archive.py). The [legacy fit](legacy/README.md) is a controlled perturbation of the released interpretation. The source decisions below govern what to investigate for a future edition.

## What the five land groups can establish

Two [northwest sections](trenches/README.md) now supply seven local bed readings. The Museum Gully log supports 39 cm for F-2 through F-4 and another 5 cm of potentially older ash. The three entries at T7S1 total 24 cm. Neither supplies a complete April thickness or a surveyed tie to the historical foot proxy. [Conditional fits](trenches/CHECKS.md) show why the treatment of a partial depth matters at the vent.

The [land investigation](land/README.md) distinguishes a 20 cm component at Sarokaja, a paired F4 and F5 entry, three unassigned intervals and two further trench leads. The [distance test](land/DISTANCES.md) rules out a common origin for all five under ordinary rounding. Two [modern shoreline comparisons](land/GEOGRAPHY.md) give opposite warnings about accepting or dismissing a coastal position. These groups remain outside the survey.

## What Tyro recovered in 1984–85

The [marine audit](marine/README.md) links the four modern rows to competing box and piston operations. A depth match can narrow the choice of samples. It cannot transfer an undisturbed surface or a sharp boundary from one core to another. See [the land section](marine/EVIDENCE.md#tandjung-sarokaja) for a separate 20 cm component reported outside the supplied survey.

## What the cruise recovered

The original Snellius expedition sampled this region in 1930, more than half a century before Tyro.

![Station groups north of the Lesser Sunda Islands and four relative-position diagrams showing logged tracks, interpolated wire positions and compilation offsets](stations.png)

The region shows **23 Snellius stations** associated with ash in Neeb's discussion. Blue symbols are four equivalents in the supplied data. Teal squares are three additional 3 cm reports. The rest indicate occurrence only. The two red distances at top refer to supplied versus compiled positions. The four lower drawings compare a different pair of positions, using the compilation relative to an estimated wire position. Small open circles are the station start and end. Very short segments overlap the central mark. See [station calculations](snellius.csv), [cruise entries](../../sources/tambora-1815/snellius-positions.csv) and [sediment entries](../../sources/tambora-1815/snellius-sediments.csv).

Van Riel's clock time for the wire sounding is a way of locating the ship during the station occupation. Interpolate each latitude and longitude linearly from the reported start to end, including the midnight rollover at 173 and 180. Treat these historical positions as geographic coordinates on WGS84 **for distance comparison**. Ship drift, wire angle, hauling delay and coordinate datum limit their interpretation. Decimal places in computed coordinates preserve arithmetic. They do not measure geographic accuracy. The four compiled positions differ by 3.1–14.5 km from this approximation. Station depth and Neeb's depth column can differ because the latter combines soundings and rounds to about 50 m.

| Station | Printed basis | Interpretation and possible failure |
|---|---|---|
| 167 | 29 cm × 80% = 23.2 cm, reported 23 | The basal clay and penetration statement on p. 93 support full recovery despite the qualification on p. 92. Recovery does not prove airfall origin. |
| 172 | 22 cm × 60% = 13.2 cm, reported 13 | Uncertain base and possible other ash. Distinguish a failed recovery at 700 m. |
| 173 | 15 cm × 80% = 12 cm | The bottom of the ash is uncertain. |
| 180 | 42 cm × 60% = 25.2 cm, reported 25 | Coarse basal ash at about 5,100 m depth. Consider basin focusing, turbidity transport and possible Sangeang Api admixture. |
| 174 | Approximately 3 cm | A distinct layer bracketed by Globigerina ooze, including at most about 1 mm above. [The age remains conditional](marine/EVIDENCE.md#earlier-and-neighbouring-evidence). |
| 175 | 25 cm × 12% = 3 cm | Mixed core, lower contact unresolved. |
| 179 | Estimated 3 cm | Mainly in the upper 10 cm of a longer sample. Check the composition of the upper 35 cm, other volcanic contributions and possible transport. |

A fraction of recovered length is a **thickness equivalent** under assumptions about the mixture, volume basis and compaction. Even a lower limit needs the identified material to belong to the target fall. Mixed or redeposited ash can bias in either direction. The original authors discuss incomplete recovery at 172 and 173. Their secondary status matters. The legacy survey uses them as exact points. At station 170 “large” describes the amount collected in a snap sample. At 171 the 55% applies to a sand preparation. The 12% on p. 96 for 197 concerns a different volcano. None supplies a Tambora bed depth.

An independent transcription of nine station entries (167, 170–175, 179, 180) agreed on the 95 fields checked and reproduced interpolated coordinates within rounding. A separate reading of Kuenen's sampling experiments and Neeb's p. 84 cautions against a uniform mechanical correction. Tube design affects penetration and length, but the reported sample lengths were taken in the tube before removal. A percentage from a sampler test cannot be applied indiscriminately to these beds.

## Historical depths and limits

[Individual readings by page](../../sources/tambora-1815/historical.csv) · [Nominal conversions](conversions.csv) · [Acceptance questions for every locality](decisions.csv)

The six point leads, one district range and one comparative upper limit in the last column of the conversions are priorities for examination. **None has been adopted.** English units use 2.54 cm per inch for reproducible comparison. Decimal conversions preserve the reported fractions without implying the same precision in the field.

- **Bima.** A shipboard observer reports a perpendicular measurement of 3¾ in (9.525 cm) near town after arriving on 19 April. Stewart gives a guessed 3½ in average. The later 1½ Fuss account would be 45 cm at a nominal 30 cm per foot. The latter could cover another place or phase. Do not average them, duplicate the related voyage or silently substitute the larger report.
- **Eastern Java and Madura.** The Besookie letter dated 16 April reports 2 in at Besuki, Probolinggo and Panarukan, and 8–10 in (20.32–25.40 cm) across the Bangeewangee districts. Treat these as related reports. The Batavian letter distinguishes an early half inch, 8 in while ash was still falling on the 12th and a greatest depth of 9 in on the 15th. Preserve the printed early date despite later doubts. The 2 in of ash at Sumenep must be distinguished from a four-foot water rise. The comparison at Gresik supports a conditional upper limit tied to Sumenep. The reference is approximate. Surabaya is compared with a guessed Bima average, weaker evidence still.
- **Sulawesi.** The journal reports 1½ in at Macassar. Moressa's 1¼ in (3.175 cm) has no established coordinate. Keep the unplaced record for historical map research. The timed 15,074-grain collection at Macassar on a 62 × 56 in surface corresponds to 0.436 kg/m² using 64.79891 mg per grain. It spans only 6–7 pm. It cannot supply total loading or thickness.
- **Island and foot reports.** The [1855 legend](../../sources/tambora-1815/zollinger/fall.jpg) says 4′ at the foot without constraining azimuth. [Page 16](../../sources/tambora-1815/zollinger/page-16.jpg) describes a different, unlocated shore report. At Sanggar preserve the phases and potential for redistribution. Central Lombok, its western portion, Bali and Sumbawa need independent location checks. At Batavia the imprecise knife-back description and the map's three strokes leave the numeric conversion unresolved.
- **Distal evidence.** The 1816 Fort Marlbro letter places dust on vegetation in higher inland settlements. The reports of sound from other stations explicitly lack a mention of ash. The later Bencoolen and Banda accounts and the Bruni narrative supply no measured 1 mm bed. Preserve occurrence evidence without turning it into a depth or inventing a detection threshold.

## Reproduce and continue

`python -m benchmarks.verify_sources --case tambora` checks input translation, the released observation atlas, provisional site reconciliation, historical readings and the recorded numerical comparison. The accepted audit warning remains until a defensible field edition replaces the legacy interpretation. The [source register instructions](../../sources/tambora-1815/README.md#check-the-archive) cover optional scans. Use `python -m benchmarks.tambora_figures --output results/tambora-figures` for both figures with the bundled [Natural Earth background](../../../src/empirical_isopach/assets/land-source.json). For a short session use the [next source test](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive).
