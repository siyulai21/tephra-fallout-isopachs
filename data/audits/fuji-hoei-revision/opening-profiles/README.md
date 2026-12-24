# Where the Hōei opening volume comes from

**The opening location is better motivated geologically than a whole-minute reference for the crater group. The fitted centre is poorly supported at either location.** In the 93-site development survey, the inferred sheet inside 500 m alone supplies 0.1335 km³, about 39% of the pointwise-median integral. The first surveyed A thickness is at 2.42 km. The regional median at the opening reaches 385 m. Near preserved western sections it reaches 35–36 m where the measured basal intervals are at most tens of centimetres. The original eruption could have deposited material that later vanished. The profiles cannot recover its amount from the surviving sections.

Treat the maps and volumes as model diagnostics. The study does not establish a new release or a corrected estimate of A. The preferred next question is why the current model assigns so much thickness to the unmeasured centre of a narrow, downwind survey.

![Source-relative ring means and signed origin effects for three fixed surveys](profiles.svg)

[Registered comparison](DESIGN.md) · [Registered location checks](ADDITIONAL.md) · [First 129 survey fits](../opening-study/README.md) · [Evidence and licensing](../../../sources/fuji-hoei-revision/opening-profiles/README.md) · [Numerical receipt](results/receipt.json) · [Geographic receipt](additional/receipt.json)

## Source interpretation

The [released survey](../../fuji-1707/README.md) uses 138°45′ E, 35°20′ N, the GVP reference for the crater group. It is at whole-minute precision and lies close to the present third crater. [Baba et al. (2022)](../baba-2022/README.md) propose an opening near the former forest limit on the chain of craters. The survey star at 138.7488155° E, 35.3406425° N in our registration lies 818 m from the release point. A second registration of the same figure puts the star only 4.7 m away. These tests locate a drawn marker. They do not find a conduit to that precision.

There are three reasons to test the star first for **A / Ho-Ia**.

1. Historical accounts and pictures, as interpreted by the authors, place the first activity near the forest limit. Charcoal at the southwestern section Loc. 2 and lack of confirmed charcoal at northwestern Loc. 1 are consistent with a limit between those exposures near 2,400 m. Different preservation or incomplete observation could also explain the contrast. Modern heights are approximately 2,350 and 2,475 m there. The star falls at about 2,469 m today.
2. Unit 1 of the proximal study occurs along the western edge of crater II, plausibly from the opening blast. Its minute pale pumice, older clasts and ash matrix suggest a surge before or synchronous with A. It provides a time and place constraint with uncertainty about the connection to the succeeding airborne fall.
3. The farther southeast fourth crater is proposed for Unit 2, probably B. Deposits recording later activity and the inferred migration toward crater I are a poor reason to centre the initial fall on I. The earlier attribution of the first pumice to II or III remains a counterhypothesis. Their centroids are 227 and 704 m from the star. The first crater centre is a geographic stress.

Section 8.3 on p. 373 explicitly allows later eruptions and crater expansion to have destroyed the first vent and nearby white pumice. The exact path or duration of vent migration during A remains uncertain. The inferred star can represent initiation without representing the entire 90-minute fall.

## The same 93 stations at five origins

Each integral here adds the pointwise median sheet over the equal-area Earth. The three map integrals are **not** quartiles of coherent realized volume. The inner contribution uses the nearest training location's equal-area polar radius. Ordinary projected distances in the [first comparison](../opening-study/support.csv) differ slightly. At the opening the first radius is 2.41667 km here versus 2.4162 km in that table. The old hull-first partition and this radial integration also use different quadratures.

| Origin | First radius km | Vent median m | Within 1 km, km³ | Inside first site, km³ | Farther out, km³ | Whole map km³ |
|---|---:|---:|---:|---:|---:|---:|
| Opening | 2.417 | 384.8 | 0.1827 | 0.1969 | 0.1424 | 0.3393 |
| Release point | 3.055 | 506.9 | 0.2408 | 0.2601 | 0.1305 | 0.3906 |
| II | 2.642 | 476.0 | 0.2252 | 0.2427 | 0.1397 | 0.3824 |
| III | 2.953 | 551.5 | 0.2614 | 0.2819 | 0.1324 | 0.4143 |
| I | 2.256 | 185.7 | 0.0891 | 0.0967 | 0.1494 | 0.2460 |

Moving from the original to the opening changes the integrated median by **−0.05125 km³**. Inside each first radius the change is −0.06322, farther out +0.01198. The domains differ. Repeating the comparison inside equal radii of 1, 2, 3 and 4 km gives −0.05803, −0.06135, −0.06171 and −0.06178 km³ respectively. Each disk is centred on its own origin. The same 20 cm digitized 1984 observation, B036, defines the inner distance in all five core fits.

Two other station choices change that result's sign. The released 69 rise from 0.2439 to 0.5446, with +0.2925 km³ of +0.3007 in the unsupported inner part. Their nearest station remains disputed MK-4, moving from 1.87 to 2.25 km. The broader 98 rise from 0.3639 to 0.4328, with +0.0614 of +0.0689 inside. Their nearest station changes from MK-3 to B036. The [source challenge](../opening-candidate/README.md) matters to the geometry as well as the depths. Differences among these results do not establish that the nearest observation alone controls them.

Requiring resolved A and B everywhere, only within 4 km, or removing all observations within 4 km gives median sums of 0.4015, 0.3813 and 0.2993 km³. Their inner contributions are 0.3532, 0.2423 and 0.1600. In the split-only survey there are 37 sites and none beyond 35 km. Little information remains about either end of the deposit.

[15 panel summaries](results/panels.csv) · [Contributions at each radius](results/cumulative.csv) · [Contrasts and signs](results/contrasts.csv) · [Common geographic controls](results/controls.csv)

## Why a large peak appears

At the opening the q25, median and q75 thickness maps at one point give 266, 385 and 556 m. That point contributes **zero area**. The [annular calculations](results/rings.csv) show how spatially extensive the peak is. Mean thickness of the median map is 284 m at 0.10–0.25 km, 127 m at 0.25–0.50 km, 35.9 m at 0.50–0.75 km, 10.2 m at 0.75–1.00 km and 2.4 m at 1.00–1.50 km. Sampled minima and maxima within annuli are finite-node statistics.

No explicit local peak term was fitted. All panels use the regional crosswind-polar continuation. Radial residuals continue quadratically in squared radius inside the first site, while directional residuals taper to zero at the centre. This does not bound how much the **mean function** can attenuate before reaching the measured fan. In the full dilution branch a term of log thickness is

$$
-3\log\!\left[1+\frac{e}{1-e}\left(1-\frac{s}{q}\right)\left(1-\frac{u}{q}\right)\right],
\qquad q=\sqrt{s^2+\rho^2}.
$$

Here `s` is the source scale, `ρ` the equal-area polar radius, `e` the eccentricity and `u` the projection in the transport direction with the spherical taper. At `e = 0.98` the multiplier is 49. At the vent the bracket equals one. Away from that centre this term alone can force many log units of attenuation. The broad prior on the common intercept then allows a much larger source amplitude to fit a measured fan after dilution.

The following **descriptive decomposition** was specified in detail after the peak was seen. The 93-site opening posterior puts 99.22% of its retained weight on the full branch with scale 3 km, eccentricity 0.98, azimuth 90° and reaches 1,000, 3,000 or 10,000 km. Those settings include the smallest candidate source scale and highest candidate eccentricity. This is concentration on a discrete family within one model, not measured atmospheric transport. The [weights](results/weights.csv) sum over residual and noise choices.

| Posterior-weighted additive term, natural log cm | Opening | Nearest site B036 |
|---|---:|---:|
| 100 cm anchor | 4.605 | 4.605 |
| Isotropic transport | 0 | −0.752 |
| Advection | 0 | +0.031 |
| Polar correction | 0 | −0.492 |
| Angular dilution | 0 | −6.145 |
| Common intercept | +5.974 | +5.974 |
| Radial residual | −0.022 | −0.151 |
| Angular residual | 0 | +0.284 |
| Expected log thickness | 10.557 | 3.353 |
| Log of the mixture median | 10.558 | 3.354 |

The [decomposition](results/components.csv) uses every retained component. It reconstructs each **conditional mean log thickness** and then weights those means. It does not decompose the mixture median, pick a representative component or estimate the effect of changing the model and refitting. The angular dilution and intercept nearly cancel at B036. The same positive intercept remains at the source. A smooth, numerically converged surface can therefore imply a large central deposit even though no station sees one.

## How much do conditional exclusions change the answer?

All interventions below modify the integrated maps **after** fitting. The caps affect only the disk strictly inside the first measurement. Crater and steep-terrain masks operate within 4 km. Outside the selected domain the map stays fixed. A change is computed directly at positive quadrature nodes. Each number is the remaining integrated surface in km³.

| Opening, core 93 | q25 map | Median map | q75 map | Median loss |
|---|---:|---:|---:|---:|
| Full field | 0.2232 | 0.3393 | 0.5435 | 0% |
| Drop all inside first site | 0.0862 | 0.1424 | 0.2607 | 58.0% |
| Limit to 0.4 m | 0.0905 | 0.1470 | 0.2655 | 56.7% |
| Limit to 1 m | 0.0950 | 0.1520 | 0.2710 | 55.2% |
| Limit to 5 m | 0.1104 | 0.1701 | 0.2921 | 49.9% |
| Limit to 10 m | 0.1223 | 0.1841 | 0.3086 | 45.7% |
| Limit to 25 m | 0.1455 | 0.2122 | 0.3421 | 37.5% |
| Drop crater union | 0.1342 | 0.2109 | 0.3583 | 37.9% |
| Drop union plus 100 m buffer | 0.1199 | 0.1904 | 0.3288 | 43.9% |
| Drop slope ≥30° | 0.2043 | 0.3121 | 0.5043 | 8.0% |
| Drop slope ≥40° | 0.2220 | 0.3376 | 0.5410 | 0.5% |
| Drop union or slope ≥30° | 0.1284 | 0.2026 | 0.3464 | 40.3% |

The comparison of core at the star minus core at the release coordinate changes sign under **every** prescribed thickness cap on the median map. The remaining differences are +0.01061, +0.00984, +0.00786, +0.00609 and +0.00203 km³ in order of increasing cap. The absolute difference shrinks. **Removing today's craters increases the absolute difference** to 0.08225 km³ and leaves the sign negative. Different centres place different parts of the inferred deposit inside present crater outlines. These choices test different physical interpretations. No cap is independently established as a field-wide limit. Even the unmodified outer 0.1424 km³ includes about 0.084 km³ beyond the most distal station in the first comparison.

[All treatments](results/changes.csv) · [Crater geometry](results/geometry.json) · [Kuroda comparison](additional/craters.csv) · [GSI sample manifest](results/terrain.json)

## Preserved beds and physical limits

An earlier section can constrain preserved A only if A was included in a measured interval at that location. A surviving local contact does not automatically constrain the initial fall or a smooth regional median. Four exposures provide the most useful tests. The [additional design](ADDITIONAL.md) was recorded after the nominal results and before the positional probes. For the 93-site opening fit the values in the last two columns are ranges over **positions**, in cm. The rings use all 36 bearings at each of three offsets.

| Exposure | Conditional scale, cm | Median at mark | Median over registration variants | Median over sampled rings |
|---|---|---:|---:|---:|
| Tsuya 2 | 100 acidic | 198 | 176–1,076 | 7.7–6,161 |
| Tsuya 3 | 10 acidic | 40.3 | 34.2–41.0 | 24.9–64.8 |
| Baba 1 | 40 basal, ~310 in named stack | 3,634 | 3,554–3,736 | 1,771–7,151 |
| Baba 2 | 12 basal, ~1,002 in named stack | 3,488 | 3,410–3,577 | 1,826–6,514 |

* **West of II and III.** Tsuya 2 exceeds the unsplit 100 cm report in all eleven transfer solutions. The opening median exceeds 100 cm on 36/36 samples at 100 m, 22/36 at 250 m and 18/36 at 500 m. The minimum at 100 m is only 100.2 cm. The discrepancy is sensitive to map error. A full acidic report need not be A.
* **Shishiga-hana.** Tsuya 3's 10 cm is a layer thickness. The table also has a separate 10 cm clast entry. [The independent reading and unscaled photograph](../../../sources/fuji-hoei-revision/opening-profiles/README.md) support the sequence. Every tested q25 map value remains above 10 cm, over all five origins, all map transfers and all sampled rings. The lowest is 13.3 cm. None of these probes lies in the modern craters. The [earlier survey comparison](../tsuya-1955/neighbours.csv) places two A readings of 25 and 42 cm about 450 m away. These may be related field reports. The exposed gully, slope, erosion, bypass, measurement direction and unresolved identity of the photographed face matter. The local report challenges a uniform reading of the regional estimate. A q25 exceedance alone is not a predictive rejection test.
* **Western margins.** The ground beneath Unit 1 and its direct contact with Unit 3 constrain what could remain in between. At the star fit, even the q25 minima over tested positions exceed 12 m for each site. This exceeds the entire approximate named stacks there. Nominal locations lie just inside the GSJ polygons, but 18 of 36 points at 100 m around Loc. 1 and 16 of 36 around Loc. 2 are outside. The discrepancy survives at these outside locations. The lowest q25 across all five origins falls to 1.48 and 0.55 m, still above the basal ranges but below the complete stack scales. Unit 1 may record surge deposition. The stack comparison is an order-of-magnitude check, not evidence of a preserved A thickness or a bound on subsequent excavation.
* **Remaining three Baba sites and Tsuya 1.** An unexposed lower contact, fragmentary probable B and basaltic cover provide no corresponding A constraint. All are retained as probes. No absent measurement becomes zero.

[Summary of all 4,750 probes](additional/sensitivity.csv) · [Individual positions and quartiles](additional/predictions.csv.gz)

The [1976 field account](../../../sources/fuji-hoei-revision/opening-profiles/README.md) describes debris movement and channeling within the craters. Its first two floor elevations lie just 10 and 21 m below their lower junctions. These are topographic differences measured long after the eruption. A transient primary thickness can exceed the local relief. Excavation can remove it, redeposition can fill a crater and a post-eruption crater floor has no necessary equivalence to a pre-eruption surface.

The [later GSJ polygons](results/geometry.json) total 1.8003 km². Crater II alone encloses about 2.09 times the area of an ellipse from the 1976 approximate lengths. Straight joins span gaps up to 127 m at II and 157 m at III. III's closing segment crosses another edge, creating a small 0.000191 km² face entirely inside II. We preserve both faces using a linework repair and count overlap once. The 100 m buffer uses the resulting union. The fine quadrature estimates 1.7882 km² inside those polygons under the core origin. Present-day slope is measured over a different scale. At the same opening mark the two GSI grids give 30.08° and 29.69°, straddling the 30° test. Elevations differ by up to about 4 m across the fixed controls. No universal slope cutoff is justified.

## Verification and replay

All 15 fits passed the model and Earth checks. The [refinement checks](results/checks.csv) passed on the first pair of local grids. The maximum relative discrepancy on either inner or 3 km sums, including the direct Earth comparison, is below 4.2 × 10⁻⁸. The largest change in any cap or mask effect is 0.95 percentage points of a total or less. These checks quantify numerical sensitivity, not geological error.

Run the [earlier survey input and engine setup](../opening-study/README.md) from the project root. To reproduce just this study, only the eleven specified complete survey fits are needed from the earlier runner. These commands assume the active environment and pinned `PYTHONPATH` from that setup. An individual case ID can be passed to the origin and profile runners to resume in short units. Completed units are checked against their input and design.

```sh
python -P -m benchmarks.pacific_hoei_study core release release-at-opening candidate origin-original origin-crater-ii origin-crater-iii origin-glo30 split-only proximal-split outside-four
python -P -m benchmarks.pacific_hoei_origin
python -P -m benchmarks.pacific_hoei_profiles
python -P -m benchmarks.pacific_hoei_profile_review --verify --out data/audits/fuji-hoei-revision/opening-profiles/results
python -P -m benchmarks.pacific_hoei_site_controls --verify --out data/audits/fuji-hoei-revision/opening-profiles/additional
python -P -m benchmarks.pacific_hoei_profile_figure --verify
python -P -m pytest -q tests/test_pacific_hoei_profiles.py
```

The default terrain input contains all 36,451 zoom-13 cells and 21 zoom-14 cells needed for replay. To reproduce from the native files, save the GSI sources as `dem-Z-X-Y.txt`, use a fresh profile scratch folder, and supply `--tiles PATH` to both the profile runner and reducer. The site checks optionally take `--kuroda PATH` for the PDF identity. The short tests need neither private source files nor large fitted packets.

[Origin controls](../../../../benchmarks/pacific_hoei_origin.py) · [Surface](../../../../benchmarks/pacific_hoei_ground.py) · [Profiles](../../../../benchmarks/pacific_hoei_profiles.py) · [Log decomposition](../../../../benchmarks/pacific_hoei_components.py) · [Reduction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/pacific_hoei_profile_review.py) · [Site checks](../../../../benchmarks/pacific_hoei_site_controls.py) · [Figure](../../../../benchmarks/pacific_hoei_profile_figure.py) · [Tests](../../../../tests/test_pacific_hoei_profiles.py)
