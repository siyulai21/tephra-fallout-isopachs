# The northwestern flank of the Campanian Ignimbrite

This experiment uses the 194-reading Campanian edition. The subsequent field review applies the common catalogue method to 195 readings. [Current evidence and matched maps](../campanian-northern-evidence/README.md)

The field audit explains most of the change from the earlier wrapped map. The revised audit adds real ash beds west and east of Campi Flegrei, but its northern and northwestern sectors have quantitative readings only within 9 km of the vent. On the 194 accepted readings, allowing compact fallout and a wind-transported population to coexist reduces the area above 1 cm in those two sectors by **47%**. The northeastern reach at 1 cm changes by **3%**. Both fits enclose 192 of 194 accepted records at that level. [Two-reach map, predictions and four volumes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-two-reach/README.md) · [Released fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/75a2b0c875c756cbc102b57f2f63e39a53231abd/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/README.md)

![Campanian Ignimbrite at matched scales. The old field has the narrowest northwestern flank. The current audit broadens it and the two-reach fit pulls it partway back.](campanian-flank.png)

## What changed in the audit

The original 128 readings represented 125 positions. The new 194 represent 192. The editions share 124 identifiers, four older anonymous records were replaced, and 70 new identifiers enter the fit. Crossing both wrapped methods with both datasets isolates the effect of the audit. The older fit reproduces the archived PR grid to within 8 × 10⁻¹² in log₁₀ thickness at every node. The table gives median primary thickness in cm. Vienna, Verona and the central Baltic are geographic reference points. The Eifel cores establish ash occurrence. [Named predictions and 95% intervals](campanian-probes.csv) · [Input hashes, training IDs and fitted scale probabilities](experiments.json) · [Earlier published map and grid](https://github.com/siyulai21/tephra-fallout-isopachs/tree/bef3348dcc48e0dc539c9db6e5da219f5eab4299/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance)

| Audit | Wrapped fit | Verona | Vienna | Central Baltic | Auel maar |
|---|---|---:|---:|---:|---:|
| Earlier, 128 | Original | 0.01 | 0.11 | 0.036 | 0.004 |
| Earlier, 128 | Released all-bearing | 0.09 | 0.51 | 0.069 | 0.008 |
| Current, 194 | Original | 2.55 | 6.06 | 1.38 | 0.51 |
| Current, 194 | Released all-bearing | 2.51 | 6.01 | 1.38 | 0.51 |
| Current, 194 | Two reaches | 1.11 | 3.09 | 0.60 | 0.18 |

- The new **KET-8022** core contains a visible **12 cm** Y-5 bed 208 km west of the vent. The two-reach fit predicts an 11.4 cm preserved bed there, or 8.5 cm with the station withheld. The earlier original fit predicted 1.1 cm of primary fallout there. A westward extent has positive field support. [Engwell, Sparks & Carey, Table 1](https://doi.org/10.1144/SP398.7) · [Named holdouts](omitted-predictions.csv)
- The **0.1 cm BSC_721** bed lies 1,878 km to the east in the Black Sea, about 576 km from its nearest other accepted site. Starting with the 124 shared IDs at their revised values, adding just this bed raises the released fit's Vienna median from 0.30 to 6.38 cm. Adding only the newly accepted Engwell marine records gives 3.02 cm, only the Italian Plinian group gives 2.26 cm, and only the POS513 cores gives 0.42 cm. Removing BSC_721 from the complete audit gives 2.71 cm. These effects depend on the other observations in the fit. [Cullen et al., p. 680](https://doi.org/10.1002/jqs.2739) · [Source decisions](../../../data/audits/Campanian-Ignimbrite/second-review/README.md) · [All crossed and omission fits](campanian-probes.csv)
- Under the earlier audit, 96% of the released fit's posterior mass lay on 3 and 12 km radial cores. On the revised audit, 99% lies on the largest 192 km core. That scale serves every bearing. A thin bed east of the source can therefore change northwestern thickness by favoring a different combination of core size, wind direction and regional covariance. P1 and P2, the new 800 and 600 cm conditional minima, enter the separate source-local fit. Withholding both leaves regional predictions identical. [Component and training receipts](experiments.json)
- In the audit's **N and NW sectors**, the farthest quantitative sites are 8.71 and 8.75 km away. Northeast records reach 3,010 km. Auel and Dehner maar cores in the Eifel contain correlated microscopic volcanic material around 1,200 km northwest of the vent. AU3 and AU4 sample the same maar. Their sediment intervals give no conversion to primary bulk thickness. RF93-75 in the northern Adriatic also establishes occurrence. Both reconstructions retain these records as occurrence evidence. [Audit coverage by bearing](../../../data/audits/Campanian-Ignimbrite/second-review/coverage.csv) · [Schenk et al., Eifel core study](https://doi.org/10.3390/quat7020017) · [Northern Adriatic source ledger](../../../data/audits/Campanian-Ignimbrite/second-review/localities.csv)

## How much the flank moves

The two-reach fit adds two positive thicknesses, one with a compact, circular transport profile and one with the existing all-bearing transport profile. It learns their relative source contribution with the same prior for every eruption. A shared wrapped field describes deviations, including turning or overlapping fans. This releases the regional fit from making both populations travel equally far. The fitted components are empirical. Individual Plinian and co-ignimbrite mass fractions would require additional stratigraphic evidence. [Mathematical specification](../../../docs/methods/wrapped-angular-covariance.md#two-transport-reaches)

The posterior shows how the flank contracts. The weight on an isotropic transport mean falls from 50% to 24%. The most directional transported profile ($e=0.98$) rises from 0.09% to 41%, including 34% on a northeast bearing of 45°. The compact population can supply thickness on the western flank while the longer-reaching population follows the measured northeastern fan. The posterior mean compact fraction of the regional field at the source is 0.54, with appreciable weight on all three quadrature nodes. [Posterior weights by reach, eccentricity, bearing and source fraction](campanian-transport-components.csv)

Sector area includes every exceedance from 292.5° clockwise through north to 22.5° on the equal-area Earth. Distances are the outermost crossings on the authalic sphere, including any detached segment. Median-field areas use 180 midpoint bearings in the sector. Doubling from 90 bearings changes the two 1 cm areas by less than 50 km². [All thresholds, sectors and directional reaches](campanian-sectors.csv)

| Median-field quantity | Released | Two reaches |
|---|---:|---:|
| Northern sector area above 0.5 cm | 2,269,223 km² | 1,241,806 km² |
| Northern sector area above 1 cm | 1,361,538 km² | 716,869 km² |
| Northern sector area above 2 cm | 753,782 km² | 374,298 km² |
| Northern sector area above 4 cm | 368,104 km² | 168,192 km² |
| Northern sector area above 8 cm | 144,504 km² | 58,908 km² |
| 1 cm due north | 1,634 km | 1,069 km |
| 1 cm northwest at 315° | 681 km | 524 km |
| 1 cm northeast at 45° | 2,928 km | 2,834 km |
| 1 cm west at 270° | 619 km | 612 km |

At Vienna the two-reach 95% primary thickness interval spans 0.037–53.6 cm. At the central Baltic it spans 0.0008–13.8 cm. The conditional probability of at least 1 cm in the central Baltic falls from 60% to 41%, at Vienna from 92% to 66%, and at Auel from 36% to 26%. A site just outside the new median contour can still have appreciable probability of exceeding it. [Exceedance probabilities at twelve named locations](campanian-exceedance.csv)

The position of the whole flank is also uncertain. In 8,192 coherent draws per fit, the median area exceeding 1 cm in these sectors **beyond 200 km** falls from 1.41 to 0.71 million km². The conditional 95% intervals span 0.071–10.24 and 0.0067–8.27 million km², respectively. Each draw keeps the same regional field across the sector. Both fits admit much broader and much narrower deposits than their median maps show. [Independent draw populations and polar-grid refinement](campanian-sector-uncertainty.csv)

## Geographic prediction and volume

Both fits use identical buffered geographic blocks, withheld quadrants, outer distance quartile, source neighborhoods and observation semantics. Scores are mean negative log predictive density or event probability on the observed log-thickness scale, equally weighted by block. Lower scores are better. Coverage is measured on held-out points, including reported minima under the repository's policy. [Paired forecasts for every held-out row](paired-heldout.csv.gz) · [Scores, coverage and numerical checks](survey-validation.csv)

| Campanian holdout | Released score | Two-reach score | Released 95% coverage | Two-reach 95% coverage |
|---|---:|---:|---:|---:|
| Four geographic blocks | 2.316 | 2.307 | 78.7% | 77.6% |
| Bearing quadrants | 2.330 | 2.333 | 69.8% | 70.4% |
| Farthest quarter | 1.412 | 1.410 | 95.8% | 95.8% |

The geographic improvement comes from one block. Its score improves by 0.179 and the three others worsen by 0.024–0.063. Coverage falls short of the nominal 95% in both geographic and quadrant holdouts. BSC_721 remains a difficult prediction. The fitted preserved median changes from 0.51 to 0.41 cm, and the withheld prediction changes from 3.76 to 3.66 cm for the measured 0.1 cm bed. The primary and preserved-bed predictions are distinct. [Omitted-station predictions](omitted-predictions.csv) · [New field and site fits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-two-reach/measured-sites.csv.gz)

Halving the angular correlation length pulls the flank much farther in, to 0.50 cm at Vienna, and worsens the geographic score to 2.546. Giving both transport populations the same wind drift produces 6.70 cm at Vienna and a score of 2.286. Sharing only the released geometric dilution correction gives 3.26 cm and a score of 2.412. Increasing the source-fraction quadrature from three to five nodes gives 2.98 cm and a score of 2.306. The northwestern boundary is sensitive to the assumed transport process even among models with similar held-out scores. [Matched specification and quadrature refits](specification-checks.csv)

Giving the two structures equal prior odds, the full regional data give two reaches a probability of 0.618. The four geographic training sets give 0.426, 0.754, 0.595 and 0.483. Choosing the higher-weight structure separately in each training set yields a held-out score of 2.336. Averaging their predictive distributions with those same training-only weights yields 2.315. At the central Baltic, weighting by the full-data evidence gives a 48% probability of at least 1 cm. These weights compare two specified transport hypotheses. A measured bed or a defensible upper limit in the currently unmeasured northern sector would provide independent leverage. [Regional evidence by survey and fold](transport-evidence.csv) · [Held-out selection and probability-weighted predictions](structural-validation.csv)

| Bulk volume, km³ | Released | Two reaches |
|---|---:|---:|
| Whole-Earth integral of the median map | 473 | 392 |
| Integrals of the pointwise 25th and 75th percentiles | 323–743 | 251–637 |
| Conditional 95% interval from coherent deposit draws | 355–1,740 | 259–1,390 |
| Multi-segment exponential | 482 | 370 |
| Power law | 22,373 | 12,267 |
| Weibull | 243 | 273 |

Both spatial integrals include fallout below the mapped outer contour. Applying the same field-support rule selects eight thickness ranks for the two-reach area fits. The power-law distal extension supplies 98.6% of its volume and diverges on the infinite plane. The tabulated estimate uses the finite Earth. [New thickness–√area plot and fits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-two-reach/volume-methods/thickness-area.png) · [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-two-reach/volume-methods/contour-selection.csv) · [Survey volumes](survey-volumes.csv)

## Transfer to the other twelve eruptions

Each of the thirteen fitted packets uses the same registered input as its comparator. The three validation designs provide 1,772 geographic predictions, 1,772 quadrant predictions and 449 distal predictions per method. Across the twelve other eruptions, the equal-eruption geographic score improves from 1.406 to 1.390. The quadrant score changes from 1.543 to 1.568 and the distal score from 1.620 to 1.649. Resampling whole eruptions gives descriptive 95% intervals for the score changes of −0.042 to +0.003, −0.005 to +0.061 and −0.011 to +0.077, respectively. Each interval includes both improvement and deterioration. [Paired validation](survey-validation.csv) · [Audit, engine and native packet hashes](survey-receipts.json)

An eruption-independent choice is to use the higher regional evidence under equal prior odds. On the full surveys that rule favors two reaches for Campanian Ignimbrite, Ilopango, Minoan, Satsuma and Tambora. It favors the released geometry for the other eight, including An-ei and Bunmei. The largest two-reach probability among all thirteen is 0.637. Choosing or averaging inside each held-out training set gives the following equal-eruption scores on the twelve transfer cases. [Full-survey and training-only weights](transport-evidence.csv) · [Fold scores and coverage](structural-validation.csv)

| Rule for the twelve transfer cases | Geographic | Bearing quadrants | Farthest quarter |
|---|---:|---:|---:|
| Released geometry | 1.406 | 1.543 | 1.620 |
| Two reaches | 1.390 | 1.568 | 1.649 |
| Higher training evidence | 1.389 | 1.551 | 1.618 |
| Evidence-weighted predictive distribution | 1.394 | 1.549 | 1.630 |

The atlas compares proximal, intermediate and full-deposit contours at identical levels and on shared geographic frames within each eruption. The overlap statistic is the median, across shared displayed thickness ranks, of above-threshold area intersection divided by union. A high overlap can conceal a local defect, so the source-area checks also trace Pinatubo's 13 cm line and the 128 cm contours at both historical Sakurajima eruptions. [Areas and outer reaches on eight bearings at each threshold](survey-contours.csv) · [Source-area detail](source-details.png)

| Three-scale maps | Geographic score, released → two reaches | Median area overlap | Visual review |
|---|---:|---:|---|
| [Aso-4](atlas/aso-4.png) | 1.214 → 1.228 | 0.96 | The northeast axis and rounded southern boundary persist. The proximal 64 cm contour contracts slightly. |
| [Millennium](atlas/b-tm.png) | 1.420 → 1.433 | 0.95 | Both medial fans branch smoothly to the east. The source loops move at high thickness and the distal eastern edge moves slightly outward. |
| [Campanian Ignimbrite](atlas/campanian-ignimbrite.png) | 2.316 → 2.307 | 0.85 | The broad northern flank recedes, the northeastern axis persists and the high source contours stay nested. |
| [Ilopango](atlas/ilopango-tbj.png) | 1.708 → 1.689 | 0.99 | Proximal loops nearly coincide. The outer northwest–southeast axis and short northern reach persist. |
| [Laacher See](atlas/laacher-see.png) | 1.616 → 1.606 | 0.97 | The innermost loop contracts east of the vent. The medial and distal northeast fan remains continuous. |
| [Mazama](atlas/mazama.png) | 1.211 → 1.232 | 0.94 | The proximal northeast shoulder shifts. The western distal flank remains narrow and the southeast medial contours move outward. |
| [Minoan](atlas/minoan.png) | 1.526 → 1.520 | 0.98 | The western sides of the medial contours remain smooth. The closed eastern maximum and outer ellipse change little. |
| [Pinatubo](atlas/pinatubo-1991-layer-c.png) | 0.968 → 0.968 | 0.98 | The 13 cm contour curves smoothly past the vent. The westward footprint persists. Distal point coverage falls from 55% to 48%. |
| [An-ei](atlas/sakurajima-anei.png) | 1.789 → 1.791 | 0.71 | The 128 cm loop contracts smoothly, but the 1 cm line extends about 55 km west, up from 17 km, and the northeast distal reach shortens. |
| [Bunmei](atlas/sakurajima-bunmei.png) | 1.481 → 1.350 | 0.82 | The 128 cm loop shifts southwest and remains rounded. Thinner western contours expand. Quadrant coverage falls from 98% to 87%. |
| [Satsuma](atlas/sakurajima-satsuma.png) | 0.962 → 0.968 | 0.98 | Inner and medial contours nearly coincide. The broad southern flank changes little. |
| [Tambora](atlas/tambora.png) | 1.352 → 1.291 | 0.97 | The source loop stays closed. The outer elliptical footprint contracts slightly along its northern and western sides. |
| [Youngest Toba Tuff](atlas/ytt.png) | 1.629 → 1.601 | 0.97 | The thick source contour contracts. Medial curves and the smooth southwest distal flank retain their orientation. |

All native full-data median maps and geographic fold numerical checks pass for the two-reach fits. An-ei's coherent-volume upper quantile differs by 10.5% between its final independent populations and retains its numerical warning. The released Bunmei fit already carries a coherent-volume warning. The case catalogue therefore retains its existing reference fits and publishes the complete two-reach Campanian reconstruction as a separate, reproducible option. [Campanian case](../../../eruptions/campanian-ignimbrite/README.md) · [Source-area comparisons](source-details.png)

## Known deposits and reproducibility

On the frozen synthetic surveys, the mean contour-area overlap with known truth increases from 0.778 to 0.813, averaging the two quadratures and four contour levels within each of 14 survey/truth pairs. Conditional volume coverage increases from 9 to 11 pairs. Both narrow eastern fans improve. One multi-lobe replicate worsens in shape, and both methods miss the diffuse distal volume under local-only sampling and the concealed sector in both invisible-sector surveys. Those hidden truths give identical observations. [Two-reach synthetic results](known-volume.csv) · [Released synthetic results](../known-volume.csv)

The original reference page reports [mean coverage over geographic blocks](../../coverage.md), even where it describes a fraction of all point records. The current results pages carry a wording correction, which changes their presentation checksums. Use the archived packets for this comparison.

The comparison uses the thirteen audits and reference packets in its December 2026 catalogue snapshot, including the 128-reading Campanian input. Run the verifier at the archived publication revision and use the frozen catalogue for the generation commands below. The source study uses its 128-reading input for the earlier map and its 194-reading input for the revised map. [Archived study revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e02faca1cced7cb636293c36d3bf300eb4fa35e0) · [Frozen catalogue and audits](https://github.com/siyulai21/tephra-fallout-isopachs/tree/271a7f4c305150329b9c609451fbc91e513cadf4) · [Thirteen full fits](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/47071589395) · [Training-fold evidence](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/47077092680)

```sh
python -m benchmarks.wrapped_angular.verify_flank

out=results/campanian-flank
packets="$out/packets"
mkdir -p "$packets"
python -m benchmarks.wrapped_angular.flank --output "$out" --grids "$out/grids"
for folder in eruptions/*/
do
    slug=$(basename "$folder")
    input="$slug"
    if [ "$slug" = campanian-ignimbrite ]; then input=data/eruptions/Campanian_Ignimbrite_second_review_fit.csv; fi
    tephra-isopachs fit "$input" --transport two-reach --output "$packets/two-reach-$slug"
    mkdir -p "$packets/regional-evidence-$slug"
    python -m benchmarks.wrapped_angular.transport_evidence "$slug" --output "$packets/regional-evidence-$slug/evidence.csv"
done
python -m benchmarks.wrapped_angular.flank_validation --packets "$packets" --evidence "$packets" --output "$out"
python -m benchmarks.wrapped_angular.flank_maps --grids "$out/grids" --packets "$packets" --detail --output "$out"
python -m benchmarks.wrapped_angular.flank_stress --output "$out/specification-checks.csv"
python -m benchmarks.wrapped_angular.flank_uncertainty --output "$out"
python -m benchmarks.wrapped_angular.known --transport two-reach --output "$out/known-volume.csv"
```
