# Reproduce the Taal comparison

[Findings](README.md) · [Sources A and B](EVIDENCE.md) · [Independent readings and editions](READINGS.md)

In a full checkout with the [tested dependencies](../../requirements-tested.txt), start at the repository root. The archived comparison needs no network access. It has no random draws.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.taal_volume --verify
python -m benchmarks.taal_plot
python -m pytest -q tests/test_taal_geometry.py tests/test_taal_laws.py
```

Use `python -m benchmarks.taal_volume --write --output results/taal-replay` for a separate copy. The [driver](../../benchmarks/taal_volume.py) verifies the exact [input](levels.csv), recomputes all 14 tables and compares numbers with relative tolerance 2 × 10⁻⁷ and absolute tolerance 10⁻⁸. It checks integration and search differences against an absolute 10⁻⁷ km³. The [graphic](../../benchmarks/taal_plot.py) regenerates from two verified tables. Tested with Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.1, Pillow 13.0.0 and pyproj 3.8.0. Calculation and plot revision `ad0653f4209c39169cfa78fedb68aee7359e7077`.

## Check the source graphics

To verify the original pixels separately, place the [article files](READINGS.md#source-identities) in a private folder as `taal.xml` and `taal.pdf`. Run `python -m benchmarks.taal_volume --verify --source /path/to/folder` with Poppler `pdfimages` (tested 25.03.0). The optional check verifies both digests, the Table 3 pairs and image probes. [Positions and calibration](../../benchmarks/taal_geometry.py) use zero-based pixel centres, right and down from the top left. Each axis has its own linear fit to tick centres, maximum residual under one pixel. Check the legends and the traces visually against the specified edition. Repeating a probe cannot adjudicate a hidden arc.

1. **Fig. 4a, p. 10** · Object 126, 1772 × 1275. Trace the green, yellow and orange outer lines for 0.05, 0.10 and 0.30 cm including water and enclosed ground. Connect visible centreline bends across short gaps at symbols, labels and coastlines, particularly west and south. The tabular colour names differ from the graphic. Use graphic levels. Of 25 samples per edge, 96.7%, 96.6% and 98.4% respectively fall within five pixels per axis of matching colour. Symbols can share a colour.
2. Convert closed polygons by the 30 km scale bar (156 pixels, square pixels assumed), then separately by 10′ map ticks from 120°40′ E and 15°20′ N, with ellipsoidal areas on assumed WGS84. Stress both scales by dropping alternate vertices in either order and moving all vertices four pixels towards or away from their mean. The [result](results/map.csv) is robust to these choices. Even the smallest stressed areas are over 1.7 times the individual entries. No test here quantifies uncertainty in the original contours, map projection or masks.
3. **Fig. 6, p. 12** · Object 151, 2053 × 1660. Use the seven observed crosses and 0–140 km ticks in the upper left. The outer cross is at column 488.2, giving √area = 61.98 km. The two hypotheses predict 62.17 and 92.76 km. See [every residual](results/plot.csv). Overlaying the running sums on the fit axis fails even though they reproduce the map.
4. **Fig. 5, p. 11** · [Exploratory design](DIRECTION.md) at `9d0d895c7644021f49ef4ec7f4f1f66aa26af2df`. Object 137, 2053 × 977. Sample 11 equally spaced columns per specified window. Weight blue minus red values of at least 25 (8-bit channels) for each vertical centroid. The near downwind cross at column 105 obscures one sample. Omit it. Regress log₁₀ thickness on labeled distance and divide −log₁₀(2) by slope. Repeat without the two endpoints.

| Direction and window in km | Full / trimmed half-distance in km | Full divided by √π | Par42 |
|---|---:|---:|---:|
| Downwind 2–10 | 2.51 / 2.53 | 1.42 | 1.40 |
| Downwind 25–240 | 16.76 / 16.76 | 9.46 | 9.49 |
| Crosswind 0.5–5 | 2.25 / 2.25 | 1.27 | 1.28 |
| Crosswind 10–48 | 2.67 / 2.67 | 1.50 | 1.50 |

[Maximum line residuals](results/directions.csv) are below 1.81 pixels. Both windows fail the 10% test on all four labeled spans. Division by √π brings all eight checks within 2%. The software gives both conventions for √area. The Fig. 5 axes say distance from source. Without the original inputs one cannot resolve an axis label, choice of reported statistic or calculation error. These lines include extrapolation past plotted observations. The slopes in the **area** model below are separate.

## Replay the central estimates

[Initial protocol](PLAN.md) at `f8c7081822e304fb530a683145799b63def10c74`. [Sensitivity questions](FOLLOWUP.md) at `eff92dae2cbc218005fba35deb28d8db493964bf`. [Area check](AREA.md) at `c6596210eb9c198ca59a0dbf9abbdf2a00063e7c` followed recognition of the area sum. Direct uses the individual entries. Bands takes running sums before the square root. Suffixes give the assumed first depth in cm. Omit drops the first row of direct and keeps the physical break at 0.5 cm. No reordering or fit of literal 4 cm.

For area A in km², x = √A in km, thickness T in cm, bulk km³ = 10⁻⁵ ∫ 2x T(x) dx. These [independent calculations](../../benchmarks/taal_laws.py) implement conventions from A Table 1 and [Biass et al.](https://doi.org/10.1186/s13617-018-0081-1) with the public 2019 [TephraFits source](https://github.com/e5k/TephraFits/blob/6ce677db72c37c21ceda0e1e5ab45314bb03e4bd/tephraFits.m) (blob `c71f56cc7c421b7b02787ae92252ae5bb685d3a0`, lines 1–9, 448–467, 591–604, 891–957 and 1105–1173). The actual installation, unrounded inputs, overrides and draws are unknown.

- [Exponential](results/segments.csv) · Least squares of ln T on x, rows 1–4 and 4–7. Join the fitted lines at their intersection. All joins are inside the overall observed range but generally lie to one side of the shared observation. This extrapolates one segment to the join. Integrate from 0 to infinity. The direct 45 cm slopes give 3.53 and 10.38 km for halving in x, or 1.99 and 5.85 km in equivalent radius. Omission reduces the volume 15% to 0.04811 km³.
- [Power](results/power.csv) · Fit ln T against ln x. Integrate T = c x⁻ᵐ only from the intersection with the proximal exponential intercept thickness to C = 130 km. All fitted m exceed two. At direct 45 cm the excluded inner 16.72 km² would add 0.01690 km³ if filled flat at that intercept. The corresponding bands addition is 0.01416. Varying only C to 104 and 156 gives 0.04088–0.04190 km³ for direct and 0.05374–0.05736 for bands.
- [Weibull](results/scale.csv) · A p. 4 Eq. 3 shows a growing exponential. Its integral diverges. Use the public program's decaying T = θ (x/λ)ⁿ⁻² exp[−(x/λ)ⁿ]. At λ, T = θ/e. With fitted n below two, θ is an amplitude and there is no finite central depth. For each λ, n let q be the unit-amplitude predictions divided by the observations. Then θ = Σq/Σq² minimizes the sum S of squared relative errors. S + ln S has the same ordering for positive S. Search 33 × 33 and 65 × 65 log grids including edges and refine local minima by bounded L-BFGS-B with analytic gradients. Skip high-loss flat regions at S ≥ number of levels − 1 − 10⁻⁸. This is a numerical search. The analytic full volume is 2 × 10⁻⁵ θ λ²/n. Quadrature checks the three regions separately and the capped integral.
- With λ in 5–20 km and n in 0.2–20 the direct 45 cm fit hits λ = 5, n = 0.58458. Lowering the λ floor to 1 yields λ = 1.733 and 0.16251 km³ instead of 0.09040. Raising it to 10 yields 0.05251. The bands fit at 45 cm has λ = 6.227 and n = 0.42958. A preliminary calculation fixing λ at 5 was unsuitable for this case. All reported fits search over both parameters. In the scale table `cap_100_cm` is the clipping depth that brings the fitted integral to 0.100 km³, likewise 78, 81 and 84 in thousandths of a km³. Blanks mean the unrestricted curve already falls short. For bands at 45 cm the 0.100 comparison requires a cap about 10.47 m high. This is a property of that curve.

[Level predictions](results/predictions.csv) and [volumes](results/volumes.csv) retain every case. The central direct estimates miss Fig. 6's 0.056797, 0.041502 and 0.09042 by −3.42, −22.71 and −1.76 units of the last printed place. All three **fail** the specified exactness check despite differences below 0.06%. The power result even rounds to 0.041 instead of 0.042 at three decimals. No [common rounding of x](results/rounding.csv) to zero through four decimals meets all three criteria. Among [128 corners](results/corners.csv) at ±0.005 km² the exponential range reaches the printed value. The power range ends at 0.041483. Corners are a sensitivity check, without a global bound on rounding. We did not reproduce the uncertainty draws or tune for a match.

## How far can the values move?

**Without a thinning law.** On increasing area ranks a nonnegative nonincreasing thickness lies between the endpoint depths on each strip. Sum each endpoint times strip width and convert cm to km. Use zero at the last edge and a hypothetical 100 cm at area zero, with final support 130² km². Without the cap or a finite extent no finite upper bound follows. The lower limit remains. The direct [limits](results/bounds.csv) are 0.02968–0.11767 km³, bands 0.04054–0.15391. For the 10% box all permitted vectors preserve ordering. The overall extrema occur at the two uniform perturbations. The direct outer range is 0.02671–0.12714 and the interval common to every vector is 0.03265–0.10819. The corresponding bands intervals are 0.03649–0.16701 and 0.04460–0.14081.

For local fractional area u on any strip, use T = high − (high − low) uᵖ. For p > 0 these profiles are continuous, meet the knots and realize (L + pU)/(1 + p) for lower and upper limits L and U. The limits are sharp by taking p towards zero or infinity. Numerical integration in area checks the [examples](results/alternatives.csv). Even at ±10%, p = 1 stays below 0.081 and p = 10 above 0.100 throughout the direct box.

**With a specified middle.** Linear interpolation of ln T against x between successive levels gives 0.04131 km³ direct and 0.06106 bands. For 0.100 km³, the required [mean interior depth](results/core.csv) is 228–256 cm direct or 152–170 cm bands, allowing anything from a maximal constant remaining tail to zero. For 0.081 the requirements fall to 145–173 and 69–87 cm. The other targets 0.078 and 0.084 reflect the ±0.003 surge sensitivity under full additivity. These arithmetic requirements may themselves violate the hypothetical cap or monotonicity. None is a field estimate.

**Can the laws meet all seven boxes?** The [necessary conditions](results/tolerance.csv) use a simultaneous hard ±10% depth tolerance with areas held fixed. A Par22 and Par44 describe errors and probabilistic results. Regression under random perturbations does not require meeting this separate criterion.

- A single kink leaves at least the first four or last four points on one log-linear segment. For each pair i < j the allowable decay rate is [ln(Tᵢ/Tⱼ) ± s] / (xⱼ − xᵢ), with s = ln(1.1/0.9). In direct45 the first two require ≥0.20637 km⁻¹ while rows 3–4 require ≤0.19260. Rows 4 and 6 require ≥0.06988 while 6 and 7 require ≤0.06223. Both blocks fail.
- In ln x, ln T is linear for a power law and concave for a decaying Weibull, whose second derivative is −n²(x/λ)ⁿ. The middle of any triple must be on or above the chord. For rows 3, 4, 7 the chord exceeds the observed middle by 0.22584, more than s = 0.20067. Even the most favorable combination needs at least tanh(0.22584/2) = 11.24% tolerance.
- Both exclusions also hold for bands45. The exponential condition alone is inconclusive at direct40. A surviving necessary test establishes no fit. Exact synthetic controls for all three families pass their respective tests.
