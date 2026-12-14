# Which size distribution does the 1931 Aniakchak sieve table describe?

[Study design](PLAN.md) · [Field and sample identities](SAMPLES.md) · [Reproduction and columns](REPLAY.md) · [Nicholson (2003), thesis](https://scholarworks.alaska.edu/uaf_grad_geosci/91) · [All 71 readings](readings.csv)

**The printed F and median use different weight distributions.** On every page of Appendix B, the percentage passing a 1 mm sieve calculated directly from the listed grams recovers F. The cumulative column and the median agree with a transformation that squares the fraction collected below the finest sieve. Anyone using the cumulative column to recover F would underestimate it here, by as much as 10.60 percentage points. The ordinary mass median of one sample cannot be located within the sieves at all.

Use the grams for the size distribution of recovered material, keeping both end classes open. Preserve the printed curves as normalized quantities. Neither estimates the sizes lost in the field or laboratory, and neither by itself gives the size distribution of the eruption. This study changes no field reading, phase assignment, isopach or volume.

![Four cumulative size distributions. At 0φ and at the 50% crossing the printed and direct curves can differ appreciably. In ANI-16T the direct curve never reaches 50% through the last sieve.](curves.svg)

## Two computations on the same page

Let P be the pan weight (labelled >4φ), C the total retained through 4φ, S = C + P and q = P/S. The [mass balance](mass.csv) closes to the printed 0.001 g on all 71 pages. S equals the sample weight W, so this source cannot distinguish use of S from use of W. An example on p. 200 (ANI-30A) has P = 7.000 g, S = 100.985 g.

* Direct mass gives q = 6.9317%, or 0.069317 as a fraction. A reported bulk pan percentage of 0.48 corresponds to 100q². All retained fractions are proportionally larger in the published distribution.
* The matching rule gives a bin of mass m through 4φ the fraction (m/C)(1 − q²) = (m/S)(1 + q). The pan gets q². This preserves the sum. In this sample the 1 mm cumulative value is 76.35%, implying 23.65% passing.
* The author gives F = 28.60%. Summing grams **passing** the 1 mm sieve, including the pan, gives 28.5963%. If that direct fraction is f, the transformed fraction passing is f − q(1 − f). The transformation thus reduces inferred passing fractions even far from the finest sieve.

Nicholson explicitly describes normalization to the ash finer than 63 µm on pp. 162–163 and notes reductions in fine-rich as well as coarser samples. This supports a deliberate normalization. The arithmetic identifies an equivalent weighting on these pages. It cannot establish the original spreadsheet formulas, the reason for squaring q or whether that operation was intended.

### Test beyond the two motivating examples

The [design](PLAN.md) was recorded at `8a2561fdc88a4f562f7d2c688e863a5f7bc8196c` after inspecting two examples and portions of six other tables. These counts test transfer within one thesis, potentially with a common template. They describe pages, including a [duplicate distribution with two field labels](SAMPLES.md).

| Printed pages | Cumulative cells | Direct match | Retained alone | Pan squared | Pan squared and pan entry, full pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Discovery, 200 and 209 | 40 | 8 | 8 | 40 | 2/2 |
| Other prior exposure | 120 | 20 | 53 | 120 | 6/6 |
| Remaining 63 pages | 1,260 | 202 | 508 | 1,260 | 63/63 |
| All pages | 1,420 | 230 | 569 | 1,420 | 71/71 |

[Page tests](curves.csv) · [All rules and six subsets](curve-summary.csv) · [F and adjacent mesh checks](passing.csv)

The tolerance here is half a printed unit (0.005 percentage points) with 10⁻¹⁰ numerical tolerance. Precisely 230 cumulative cells allow direct and squared predictions to print alike, including the final 100% entries. All 71 bulk pan entries agree with 100 minus the 4φ cumulative percentage. They are two renderings of one result. The largest absolute error for the squared rule is 0.00499919 percentage points among cumulative values, 0.00498740 in the pan. The ordinary rule misses **every pan percentage**, including after half-place allowances on every mass. Closing on the retained weight alone (zero pan) matches the full curve and pan on pp. 202 and 207, where the reported pan rounds to zero.

The F definition on p. 162 and in Fig. 24 includes all classes finer than the 1 mm sieve. The direct test matches 71/71 with a maximum discrepancy of 0.004773 percentage points. Taking the printed complement, using transformed fractions, including the 0φ bin, or dropping the 0.5φ bin gives zero matches each. The last three conclusions persist with the mass allowances. F here is a sample statistic. The 34% T1 fragmentation on p. 42 refers to a spatial criterion on the dispersal axis, so this agreement alone cannot verify that number.

## Could the pan be a subsample?

An ordinary fine aliquot recombined at its measured share leaves q unchanged. If P represented a known fraction of a larger fine component, expanding just that aliquot would raise q. To interpret the printed bulk percentage (fraction p) directly as a mass share requires a fine-to-retained weight multiplier of

```text
a = [p/(1 − p)] / [P/C]
  = q/(1 + q)                when p equals q² before printing
```

No common relative multiplier fits. From the [required weights](required.csv), even after allowing for rounding, p. 205 requires a ≤ 0.00757, while p. 186 requires 0.33589–0.33611 (rounded bounds). A constant blank subtracted from P would have to be 1.056–1.071 g for p. 219 and 240.406–240.487 g for p. 177. A hypothetical wet fraction of the pan removed at fixed C would reach about 66.4% even at the low end, rising towards 100% in coarse samples. Thirteen pan percentages print as 0.00 despite positive P. In those cases the upper bound on the required total holding P fixed is infinite. Zero to display precision gives no justification to discard measured mass.

At fixed C the hypothetical total would be C/(1 − p). Holding P fixed requires P/p. Neither construction can agree with W on any page even with the half-place enclosures. For p. 177, W = 907.733 g versus about 667.29 g or 2,518.30 g respectively. The largest allowance around the original W − S is 0.0105 g. W may itself be calculated. Agreement of printed sums cannot test the recovery of the original field sample.

The procedure on p. 17 describes soaking, low-pressure rinsing, settling for at least 48 hours, siphoning excess water, heat lamps for the fines and oven drying at 200 °F for the retained grains overnight. No pre-sieve dry balance, individual split proportions, wet weights, residual water measurements or such tare adjustment are specified there. Siphoning, handling or imperfect drying could change the recovered grams before any calculation. The required multipliers quantify how large such a hypothetical adjustment would have to be.

The pan is labelled <0.063 mm. An ideal 4φ diameter is 0.0625 mm. There is no resolution within either the pan or the adjacent class. [Combining the pan with the 4φ retained class](boundary.csv) never matches the printed pan as a direct share. Squaring the combined fraction could still give the same rounded pan on 38 pages, but never reproduces the actual two-bin share implied by the 3.5φ cumulative. More importantly, at least 11 of the 18 cumulative points through 3.5φ on **every page** disagree with direct fractions. A change confined to the boundary between the two finest classes cannot cause that pattern.

## What changes about median size and sorting?

The [quantile calculations](quantiles.csv) use linear interpolation in φ at the first boundary reaching the target. Page 162 lists φ95 through φ5 against 5 through 95 cumulative wt% in the opposite order to that supported by the cumulative column. For example, ANI-30A has 45.75% at −2φ and 55.10% at −1.5φ, consistent with the stated median of −1.77φ. Its φ95 = 2.97 agrees at 95%, and φ5 = −4.08 at 5%. The tests follow increasing cumulative mass from coarse to fine.

| Statistic | Direct hits / closed | Squared hits / closed | From printed cumulative / closed |
| --- | ---: | ---: | ---: |
| φ5 | 21/67 | 66/67 | 63/67 |
| φ16 | 13/70 | 70/70 | 70/70 |
| φ50 | 4/70 | 71/71 | 71/71 |
| φ84 | 0/63 | 64/66 | 63/66 |
| φ95 | 0/59 | 63/63 | 63/63 |
| Difference-form sorting | 0/55 | 57/59 | 57/59 |

The [sorting equation](signs.csv) on p. 162 shows addition within both numerators. With the author's reported percentiles it yields 61 negative values and no matches, even allowing rounding. The usual difference form (φ84 − φ16)/4 + (φ95 − φ5)/6.6 reproduces 66 of 71 values at face value. The five misses on pp. 170, 173, 179, 220 and 221 all admit rounding of the four input percentiles and the output. This tests the arithmetic within the report. It cannot establish the accuracy of the input percentiles.

### Contradictions that survive a second look

Three closed percentiles disagree with interpolation on the transformed masses. A second reader checked the values and cumulative brackets against the original scans.

| Page, sample | Target | Printed φ | Bracketing sieves, cumulative % | Interpolation on transformed masses |
| --- | ---: | ---: | --- | ---: |
| 206, 38H | 84 | −1.13 | −1.5 to −1, 79.32 to 85.30 | −1.109 |
| 211, 42A | 84 | 0.06 | −0.5 to 0, 83.03 to 91.39 | −0.442 |
| 230, 64A | 5 | −5.41 | −4 to −3.5, 3.14 to 13.85 | −3.913 |

The last two even fall outside the brackets. They are compatible at print precision with retaining the increment but starting 0.5φ higher and 1.5φ lower, respectively. This observation came after inspection. It identifies no particular cause. The first difference is smaller and also unresolved. Interpolation from the rounded cumulative column alone introduces four more small misses (pp. 170, 179, 202, 217) that disappear with the transformed masses.

An end class supplies only the direction of a bound. All 18 open quantiles of the squared curve respect their bounds as printed. Extending the sieves by half a φ at each end would recover all five open coarse values and four of five open φ84 values. It recovers **none** of the eight open φ95 values. These range from 4.79 to 5.40φ. In particular, p. 186 reports φ84 = 4.69 and φ95 = 5.40, where the half-φ extension gives 4.19 and 4.40. The extension and clipping to the last boundary are sensitivity calculations only. The [sorting sensitivity](sorting.csv) and [scores](scores.csv) keep those calculations separate.

### Size of the effect

With the repeated vector counted once, the median diameter ratio (transformed divided by direct) is 1.018 among 69 comparisons supported by both closed curves. The largest is 3.961 on p. 188, where the median moves from 3.500φ to 1.514φ under the linear interpolation. On p. 186, 50.595% of the recovered weight lies in the pan. Its direct median is finer than the nominal 63 µm sieve. Normalization gives 2.311φ, about 201 µm.

| Change after squaring | Distinct vectors compared | Median change | Range |
| --- | ---: | ---: | ---: |
| Pan, percentage points | 70 | −1.694 | −24.996 to −0.294 |
| Passing 1 mm, percentage points | 70 | −1.423 | −10.601 to −0.248 |
| Median φ | 69 | −0.025 | −1.986 to −0.005 |
| Difference-form sorting, φ | 54 | −0.043 | −0.275 to −0.008 |

These comparisons omit unsupported endpoints for each metric independently. Excluding both copies changes the median diameter ratio to 1.017. No inference about an average layer, site or eruption follows from an unweighted summary of these selected samples.

[Paired changes](paired.csv) · [All exposure and repetition scenarios](shifts.csv) · [Table 7 disagreements](summary-check.csv)
