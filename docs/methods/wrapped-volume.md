# Thickness–area and whole-deposit volume

The [current SPS method](steered-single-field.md#anchored-segmented-exponential) uses a tiered screen and anchored segmented exponential. The older selection rules below remain available as sensitivity checks. Regional Reach and the wrapped archive apply these rules to their respective median grids. Use the [primary numerical rules](../OUTPUTS.md#numerical-checks-for-the-two-preferred-models) for Angular Reach. The posterior and joint draw calculations below apply only to wrapped angular covariance. Near-vent and distal observations both inform the same field. The volumes describe bulk fallout. Conversion to dense-rock equivalent requires an independent density model. [Current plots and maps](../../eruptions/README.md)

## Selecting contours before fitting a tail

Use the median field to construct candidate contours at quarter-octaves, $2^{k/4}$ cm, between the accepted observations' reported endpoints. The complete superlevel area $A(t)$ includes detached patches and excludes holes. These ranks are selected for fitting the thinning laws. The map display uses its own outer and inner contour limits. [Isopach map conventions](../OUTPUTS.md)

- Require at least three distinct locations on each side of a rank. Each site must place both the mapped thickness and its reported value or admissible interval on that side. An upper bound supplies evidence on the thinner side when its limit lies below the contour. Replicates at one coordinate count once. Lower-only values follow the reported-minimum rule.
- Require at least half the total contour perimeter inside the survey convex hull in the equal-area chart. The hull can span large gaps between transects. Retain contour-specific row IDs and the perimeter fraction in `volume-methods/contour-selection.csv`. The [local support audit](supported-isopachs.md) separately tests sensitivity to geographic deletions. Exclude levels reaching the antipodal rim or changing area by more than 5% on the coarser mesh.
- Use the longest consecutive run of at least five eligible ranks with strictly decreasing positive areas. This spans at least a factor of two in thickness. Ties use the thicker outer anchor. Repeat at 90% perimeter coverage and with site brackets alone. If the majority screen has no band, report the bracket-only fit explicitly. When neither produces a band, publish the direct integral and mark the curve estimates unavailable.

## Integrating the fitted field and distal continuations

For the direct estimate integrate the pointwise median $T_m(s)$ over Earth. For a curve estimate, let $t_*$ be the thinnest selected contour, $x_*=\sqrt{A(t_*)}$ and $X=\sqrt{A_{Earth}}$. Integrate the complete mapped columns where $T_m\ge t_*$. Fit the thinning shape $f(x)$ across the selected ranks and scale its continuation to $f(x_*)=t_*$. The mapped core and the distal continuation give

$$
V=10^{-5}\int_{T_m\ge t_*}T_m(s)\,dA+10^{-5}\int_{x_*}^{X}2x f(x)\,dx.
$$

The second term counts whole columns thinner than the anchor. Integrating $A(t)$ from zero to $t_*$ would also count the base of every thicker column, adding $10^{-5} t_* A(t_*)$ km³. The [Novarupta comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/novarupta-1912/README.md#three-ways-to-count-a-centimetre) uses both quantities to test whether separate layer curves could sum to the mapped deposit.

To compare the same thickness across cases, first check the anchor. For example, at a 2 cm anchor the exponential integral includes columns between 1 and 2 cm. At a 0.5 cm anchor it omits the mapped columns between 0.5 and 1 cm. The [Novarupta and catalogue comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/novarupta-1912/EXPONENTIAL.md) takes both cases into account.

Each estimate uses the same mapped core at the outer anchor. A whole-profile sensitivity retains the mapped core inside the thickest selected contour and integrates its reanchored law through the fitted and distal parts. The case tables give both versions and the fitted coefficients.

| Thinning law | Estimation and extrapolation |
|---|---|
| Multi-segment exponential | Fit continuous, nonincreasing straight segments in log thickness against $x$, with at least two ranks per segment. Examine every identifiable segment count. Choose among counts estimable in the training prefixes by forecasting consecutive outward ranks from 55%, 70% and 85% of the sequence. Average absolute log errors and use the simplest tied count. The last fitted slope continues beyond the anchor. The count describes curvature across correlated area ranks. |
| Power law | Fit the log–log slope and intercept. The finite-Earth integral uses the logarithmic limit at exponent two. An exponent at or below two implies unbounded distal mass on an infinite plane. The table flags the dependence on the physical upper integration limit. |
| Weibull | Fit the tephra Weibull profile $T(x)\propto x^{n-2}\exp[-(x/\lambda)^n]$ in log thickness. Allow $n>2$ when its maximum lies inside the first retained area. Flag flat or unidentified scale parameters. The analytic integral uses continuous limiting forms. |

The selected contours are correlated outputs of one spatial fit. Rank prediction measures the extrapolation of the fitted shape. Geographic holdouts score predictions at observations. Coherent posterior draws give conditional volume uncertainty for the wrapped model. Differences among fitted tails and survey screens measure sensitivity to those choices. [Tephra thinning laws and Weibull formulation](https://doi.org/10.1130/G32769.1)

## Can the curve predict thickness at a particular place?

An area law leaves the locations of the columns unspecified. One [development comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/distal-tails/README.md) keeps the ordering of the direct median map. At a site with mapped thickness $t<t_*$, use $x=\sqrt{A(t)}$ in the reanchored final exponential. This retains the nested shapes and changes the labels on their boundaries. Provided no thin level occupies positive area, the resulting map has [the intended volume](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/distal-tails/CHECKS.md). A better fit at sampled points can still give a poorer whole-deposit integral.

## Reproduce a case

```sh
tephra-isopachs fit ytt --model wrapped-angular-covariance --output results/toba
tephra-isopachs volumes ytt --fit results/toba --output results/toba/volume-methods
```

The volume command verifies the all-site fit receipt and uses its signed median grid. The source-separated publication and its original integration rules remain available at the archived revision. [Archived integration rules](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ebe33d34d535d3bd768241a335cc8c00321a2c85/docs/methods/wrapped-volume.md)
