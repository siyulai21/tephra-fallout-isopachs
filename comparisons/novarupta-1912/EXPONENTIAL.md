# Does an exponential put less fallout in thin beds?

[Novarupta reconstruction](../../eruptions/novarupta-1912/README.md) · [Layer comparison](README.md) · [All cases and screens](exponentials.csv) · [Thresholds](thin-thresholds.csv)

**Yes for Novarupta.** Of the 4.28 km³ difference between the two estimates, **3.89 km³ (91%)** comes from places where each estimate puts the whole bed below 1 cm. The remaining 0.39 km³ comes from the 1 to <2 cm band. Both retain the same 11.80 km³ at 2 cm and above.

![At the same square root of area the direct curve flattens relative to the exponential. Volumes below 1 cm are 6.62 and 2.73 km³ respectively.](exponential.png)

Both calculations integrate thickness over area. If the map is sorted from thickest to thinnest, integrating that entire curve gives exactly the same volume as integrating the map. With $x=\sqrt A$ in km and thickness in cm, a strip contributes $2\times10^{-5}xT(x)\,dx$ km³. The horizontal axis measures square root of area, so a wide span at large $x$ can contribute substantial volume even under a low curve.

**The difference arises when a fitted straight line replaces the curved outer part on the log-thickness plot.** The primary [exponential](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) continues from 2 cm at $x=393.44$ km with a final decay rate of 0.005242 per km of $x$. Each further 132 km halves its thickness. On the direct map the next two halvings, from 2 to 1 to 0.5 cm, take [160 and 191 km](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/thickness-area.csv). The gap grows farther out. The exponential replaces columns below 2 cm, including thin ones **within** the survey radius. Our [earlier test](README.md#where-to-look-for-a-discrepancy) held everything there fixed.

## Does the 1 cm footprint explain the difference?

| Calculation | Area ≥1 cm (km²) | Below 1 cm (km³) | Share | Total (km³) |
|---|---:|---:|---:|---:|
| Direct map | 305,739 | 6.62 | 32.3% | 20.53 |
| Released exponential from 2 cm | 276,325 | 2.73 | 16.8% | 16.25 |
| Same exponential rate starting at the mapped 1 cm | 305,739 | 2.84 | 16.9% | 16.75 |
| Extend the line through the mapped 2 and 1 cm points beyond 1 cm | 305,739 | 3.60 | 20.6% | 17.51 |

The last two controls leave every mapped column of at least 1 cm intact. They still lose 3.78 and 3.02 km³ respectively. The last rate is 0.004346 per km. These are deliberate sensitivities. At 1 cm only 26.6% of the perimeter lies inside the hull and only one station brackets the thinner side. The [selection rule](../../docs/methods/wrapped-volume.md#selecting-contours-before-fitting-a-tail) requires at least half the perimeter for the main comparison and three stations on each side.

**This explains much of the historical disagreement, with a residual on both sides of 1 cm.** Relative to the 1.81 km³ sum of published thin volumes, the primary exponential removes 81% of the map's 4.81 km³ excess. Even 2.73 exceeds the generous 1.855 km³ ceiling from the [four layer curves](READINGS.md#reintegrating-the-layers). The 17.18 km³ accumulated estimate with at most 1.81 thin also requires at least 15.37 km³ in whole beds at least 1 cm thick. The direct map gives 13.91 and the exponential 13.52. A closer total can mask compensating errors.

Moving to other [contour screens](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) matters. With 90% perimeter coverage the exponential starts at 4 cm and yields 1.97 thin out of 14.58 km³. With site brackets alone it starts at 1.189 cm and gives 3.38 thin out of 17.24 km³. None resolves the layer comparison. A sum of layers with different axes, rates and footprints need not follow the last slope of a fit to their total.

## Is the effect general?

Among the 35 targets in the 18 December 2026 edition, 34 have a principal exponential. **33 of 34** give both a smaller volume and a smaller share below 1 cm than direct integration. The median of the 34 volume ratios is 0.364. This describes this collection and its fitting conventions. It includes narrower targets such as Pinatubo Layer C. Hunga has insufficient contour evidence for this comparison.

The exception is [the Millennium Eruption](../../eruptions/b-tm/README.md). The continuation begins at 0.707 cm. Its 6.88 km³ plus the retained 1.93 km³ from 0.707 to <1 cm gives **8.81 km³** against **8.34 km³** direct. Omitting that band would reverse the conclusion. The direction here changes under the stricter 90% rule (8.33 versus 8.34). For all cases the majority screen gives 29 smaller out of 30, site brackets alone 33 of 34 and the 90% rule 20 of 20. These overlap.

**Adopt the comparison. Keep both estimates.** The contrast recurs across maps fit by the same method. It cannot show whether the mapped tails are too heavy or the exponential tails too light. Test the predicted area of thin beds using independent, geographically balanced surveys with known detection limits and bed completeness. A thickness–area law alone predicts no azimuth. Agreement with a published total is insufficient for selecting a continuation or a phase model.

**Follow-up.** In a [geographic test](../distal-tails/README.md#novarupta-at-the-same-17-beds), we kept the training map’s spatial ordering and changed the outer thinning curve. The exponential increased error at every measured bed in the farthest quarter of Novarupta’s survey. This uses a different slope from the full-map comparison above. It tests forecasts at sampled places, leaving the true area of thin fallout unresolved.

## Calculation and checks

[Exploratory plan and prior exposure](TAIL-PLAN.md) · [Code](../../benchmarks/novarupta_exponential.py) · [Tests](../../tests/test_novarupta_exponential.py)

For an outer anchor $(x_*,t_*)$ and rate $k>0$, continue $T=t_*\exp[-k(x-x_*)]$. For $h\le t_*$ set $b=\min(X,x_*+\log(t_*/h)/k)$ with $X=\sqrt{A_{\mathrm{Earth}}}$. Integrate only the columns thinner than $h$,

$$
D_h=2\times10^{-5}\frac{h}{k^2}\left[1+kb-(1+kX)e^{-k(X-b)}\right].
$$

For anchors below 1 cm, subtract the mapped volume enclosed at 1 cm from the exponential total. This keeps the relevant mapped band. The primary table uses [survey integrals](https://github.com/siyulai21/tephra-fallout-isopachs/blob/fea776a7dbccc85af3688a57fa5afac9869ffbed/comparisons/README.md#catalogue-results) for direct quantities. Areas come from the grid or the released contour calculation and can differ slightly on the same map. The archived `distal_km3` covers everything below the anchor. At Novarupta its 4.458 km³ includes 1.724 km³ in the 1 to <2 cm band.

Use revision `b6db2bcd911d5685750c50400b17e2b0b14fa94f` with the [tested packages](../../benchmarks/README.md). Use `--output results/exponential-check` instead of `--verify` for a fresh table and graphic. Each principal row is marked in `exponentials.csv`. The threshold file gives nested volumes. Do not add them.

```sh
python -m benchmarks.research_status --verify
python -m benchmarks.wrapped_angular.survey_extent --verify --cross-check
python -m benchmarks.novarupta_exponential --verify
python -m pytest -q tests/test_novarupta_exponential.py
```

* Verified all 84 available exponential totals and tails within relative $10^{-7}$. On Novarupta's archived grid, clip radial intervals at each level. Angular orders 4 and 12 after splitting at knot crossings agreed within 0.001 km³. Independent bounds use the lowest and highest log thickness at the four corners of each polar cell. Even the lower bounds exceed all three continuations at each threshold.
* Two readers worked separately with the [guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `027921c0a0304f8293ab9a303fdea5df8035947e`. The first had only the volume method documentation, Novarupta method JSON, method CSV and contour table. Limit 20 CPU seconds, 10 MB, 22:52 UTC. Before comparison the reader calculated 6.621604, 2.733425 and 2.837473 km³, using analytical integration and quadrature with 0.001 km³ tolerance. The grid and archived 1 cm contour differ by less than 0.1 km². Answer SHA-256 `2b6cee092fdbb8a70fbf5f11c43347f87c05813e253f433ff1822a6ad25c75e7`.
* The second had the method description, principal volumes, survey extent, method and contour CSVs and Earth area. Limit one CPU minute, 30 MB, 22:55 UTC. The reader saw a partial preview of the catalogues before recording the design. Without the stored coefficients, the reader inverted each principal tail volume for its rate by bisection, checked with Simpson integration and recovered the same exception. All 34 thin volumes agreed with our export to relative $10^{-10}$. Using direct grid subtraction at the five anchors below 1 cm changed no signs. Inferred table SHA-256 `7f3b5af8fc89116886a91c1f690c5a4872216efbfa23f0c96908bd4803552200`. The private working files have no guaranteed retention. Both readings check arithmetic on shared data. Neither supplies independent field validation.
