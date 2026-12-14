# Reconstructing the old known deposits

The [frozen archive](../../known-inputs/) contains twelve different station arrays. The two invisible-sector arrays each admit two alternative true deposits. The resulting fourteen targets share observations, survey designs and simulation code. Each target has two evaluation grids and four contour levels. The original 112 score rows therefore contain fourteen volume comparisons, with only twelve fits.

The [independent reconstruction](../../../../benchmarks/wrapped_angular/calibration_reference.py) checks the field values, sampling layouts, noise draws, censoring and row identities against the frozen arrays. The archived observation bytes remain the inputs to every fit. Every station array passes its file checksum and the original [numerical hash](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/footprint_challenges.py#L49-L53). Appending the distant stations preserves all 72 original rows exactly. The reconstructed coordinates match within $10^{-9}$ km and the log readings and fields within $10^{-10}$.

## Origins and independent checks

The source links below refer to the revision that first committed the frozen inputs. The old manifests for seeds 90 and 91 contain a SHA-256 digest for a separate exporter. We could recover the underlying generators from repository history, but could find no tracked Python file matching that exporter digest. One additional layout was inferred from the deposited simulation, as described below.

| Test | Source of field and survey | Check on the reference volume |
|---|---|---|
| Multi-lobe | [Jittered radial grid and secondary Gaussian hill](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/support.py#L24-L51) | An exponential in the original equal-area chart plus a translated Gaussian give 52.4198 km³. The omitted part beyond Earth is negligible at the reported precision. |
| Invisible sector | [Station selection and hidden hill](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/directional.py#L18-L33) and [two true fields](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/nested_reach_challenge.py#L55-L70) | Both totals follow analytically from the radial background and a compact extra lobe. |
| Narrow eastern fan | [One-sided survey and angular reach](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/nested_reach_challenge.py#L33-L52) | The published calculation integrates each radial exponential and averages over 65,536 bearings. |
| Turning fans | [Bent rays and random log-radius stations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/directional_challenges.py#L72-L89) | The original numerical reference of 99.400289 km³ is about 0.000005 km³ higher than the independent product rule. This difference leaves all interval classifications unchanged. |
| Matched two fans and diffuse global tail | [Parameters and local network](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/benchmarks/mass_mixture.py#L27-L44) and [spherical kernels](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/src/empirical_isopach/models/mass_mixture/geometry.py) | Each field is normalized to 120 km³ on the sphere. Gaussian and power-law components integrate in $u=1-\cos\theta$ on $[0,2]$, where $\theta$ is angular distance from the component centre. |

The independent product rule integrates thickness in a logarithmic radius with scale 20 km. It uses 96 and 160 Gauss–Legendre nodes and twice as many uniformly spaced bearings, with a phase shift of 0.37 bearing steps. The two estimates must agree to relative tolerance $10^{-9}$. For the invisible sector the analytic integral replaces the product rule. All recovered reference totals must match the archived labels to relative tolerance $10^{-7}$. These checks use the WGS84 authalic disk centred at latitude 0°.

Separately, two [log-radius Sobol grids](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f0384c8207f44acdfff1e34ebb7f72d9e991e5c0/src/empirical_isopach/models/directional/ensemble/integrals.py#L61-L68) with 8,192 nodes, radial scale 50 km and scramble seeds 51071 and 68389 reproduce every frozen evaluation array. The weighted integral of the hidden alternative has the largest relative error, 0.62%. The independent checks distinguish the reference volume from this lower-resolution numerical integration.

## How the distant positions were recovered

Each spherical survey has a local and an extended version. In the extended version, sort the extra sites by identifiers 72 through 103. In equal-area polar coordinates they occupy four rings at 1,200, 2,400, 4,800 and 8,500 km, with one bearing per 45° sector. The two shapes share the same extra positions.

For each bearing $\theta_i$ clockwise from north, define $f_i$ as the fractional part of $4\theta_i/\pi$. Under an affine jitter of uniform random variates, $(f_2-f_0)/(f_1-f_0)$ is independent of the scale and shift. Comparing this ratio with the first three PCG64 draws for integer seeds starting at zero found a match at **218731**. All 32 fractions agree with a uniform draw between 0.1 and 0.9 at that seed. As a separate check, the next 32 normal draws with standard deviation 0.15 reproduce the observation errors in log centimetres on the diffuse field. The two-fan extension has eight detections followed by 24 upper limits at 0.01 cm. The same generated deviations and censoring rule reproduce all those reported values.

This is one compatible generator. Neither the unique historical seed nor the unreported readings below those 24 limits can be established from the archive. All model comparisons use only the documented upper limits.

## Why two quite different totals can agree everywhere measured

For the invisible-sector tests let $r$ be authalic radius in km and $d$ distance in the equal-area disk from $(100,100)$ km. The alternative adds

$$
H(d) = 2000\max(1-d^2/50^2,0)^3\ \mathrm{cm}
$$

to the background $\exp(5-r/60)$ cm. All sites have $d>50$ km. Direct radial integration gives an additional $10^{-5}\pi(50)^2(2000)/4=39.2699$ km³, raising 33.5703 to 72.8402 km³. This lobe accounts for **53.9%** of the alternative volume.

The background everywhere on the added disk exceeds $\exp(5-(100\sqrt{2}+50)/60)>6.10$ cm. The 0.5 and 2 cm footprints are therefore identical under the two truths. The disk occupies only **2.14%** of the 0.5 cm footprint. A high overall area coverage can coexist with a severe local miss.

For a common point estimate, the triangle inequality on log volume gives a worst-case absolute log error of at least $\tfrac12\log(72.8402/33.5703)=0.3873$, a factor of 1.473. A procedure attaining at least 95% coverage separately under both observationally identical truths would have to cover both simultaneously with probability at least 90% over repeated observations. Multiplying the positive hidden hill by an arbitrary constant would still preserve all measured values and both outer footprints. A finite upper bound therefore requires additional physical assumptions or observations.
