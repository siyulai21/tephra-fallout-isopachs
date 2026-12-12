# Wrapped angular covariance

The model estimates primary fallout thickness across Earth. Thinning can change with distance and bearing. All accepted observations, including near-vent sections, condition the same wrapped field and thinning parameters. Each eruption uses the same likelihood and prior families. [Matched results and three-scale review](../../comparisons/README.md)

## Regional thickness

Work in vent-centred WGS84 Lambert azimuthal equal-area coordinates. Rescale the two chart axes to the authalic disk. Write $r$ for the disk radius in km, $R$ for the authalic Earth radius, $u$ for the bearing, $s$ for a source scale and $q=\sqrt{s^2+r^2}$. The angular taper $h=(r/q)\sqrt{1-(r/2R)^2}$ removes the bearing singularities at the source and antipode.

The conditional mean is an advected, attenuating source kernel. With bearing $b$, reach $L$, eccentricity $e$, $\alpha=1/[L(1-e)]$ and along-fan distance $d=r\cos(u-b)\sqrt{1-(r/2R)^2}$, it is

$$m=\log 100+\log[(1+\alpha q)/(1+\alpha s)]-3\log(q/s)-\alpha(q-s-ed).$$

Mix over six reaches from 30 to 10,000 km, four eccentricities and four core scales. An isotropic candidate carries the same mass as all 16 bearings of any one directional eccentricity at that reach. These scales define priors and do not set an outer deposit boundary.

A Gaussian correction to log thickness uses seven cumulative transitions $g_j(r)=r^2/(r^2+B_j^2)$, with $B_j=3\,4^j$ km and $j=0,\ldots,6$. For each transition the angular covariance has Fourier coefficients proportional to $\exp(-m^2\ell^2/2)$ through order eight. Independent normal sine and cosine coefficients for each order multiply $g_j h^m$. A shared intercept and the radial terms permit azimuthally uniform deposition. The angular length matches the mean-square derivative of a three-harmonic reference. Normalization preserves the reference variance at every radius. Signed cumulative increments can bend or broaden a dispersal fan and permit overlapping lobes. The posterior can also admit a local maximum away from the vent. [Basis and prior weights](../../src/empirical_isopach/models/wrapped_angular/geometry.py)

## What a site measures

The likelihood distinguishes primary thickness from a preserved section. It integrates over independent log scatter and an optional Matérn-3/2 covariance of local bed residuals on spherical chords. These residuals contribute to predicting a new observed bed. The primary isopach integrates the wrapped field coefficients. Measurements and reported minima have the same point likelihood, upper limits use a cumulative probability, and ranges use the probability between both endpoints. [Observation policy](reported-minimum-fitting.md)

The registered vent is the origin. Rim and flank observations can affect contours from the proximal footprint to the distal fan through their shared posterior. The site fits, geographic holdouts, and contour-support records show the uncertainty in extrapolating between and beyond the measured sections. The earlier source-area experiment is preserved with its original data and results. [Source-separated edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebe33d34d535d3bd768241a335cc8c00321a2c85/eruptions)

## Inference and volume

The released all-bearing fit screens 225,792 combinations of regional geometry, covariance and observation scatter. The two-reach fit screens 677,376 combinations. Gaussian conditioning gives the exact point likelihood. A marginal screen retains at least 99.999% of its proposal mass. The code recomputes correlated bounded-event likelihoods for retained candidates, uses two independently scrambled importance populations to correct the bounded Gaussian proposal, and records residuals, effective sample sizes and evidence differences. [Regional inference](../../src/empirical_isopach/models/wrapped_angular/regional.py) · [All-site likelihood](../../src/empirical_isopach/models/wrapped_angular/fitting.py)

The principal bulk volume integrates the pointwise median primary thickness over the physical Earth. Integrated pointwise quartiles accompany that estimate. A separate 95% interval integrates coherent fields, each with one set of coefficients. The whole-field interval uses two independent populations, starting with 256 draws each. If estimates still disagree at the historical limit of 16,384 draws each, the solver tries 65,536 per population with smaller spatial batches and the same tolerances. A failed final check remains a warning. Both interval endpoints and the median must stabilize under spatial integration, sampling refinement and comparison of the populations. The volume computation uses positive quadrature in disk annuli. The published map is also integrated on its polar grid and checked with independently scrambled coordinates. The recorded annulus at the farthest station exposes the contribution beyond the survey. [Earth integrals](../../src/empirical_isopach/models/wrapped_angular/integrate.py) · [Alternative distal laws](wrapped-volume.md)

[Contour eligibility and four global volume estimates](wrapped-volume.md) · [Current maps and thickness–√area plots](../../eruptions/README.md)

## All-bearing continuation

For each transport shape with bearing $b$, all training positions give an opposing-bearing interpolation variance $v$ between zero and one. Write $c=s/q$ and $t=d/q$, with the projection and kernel above. All candidate transport means receive the finite-source addition

$$-3\log\!\left(1+v\frac{e}{1-e}c(1-c)\left[\frac{1-t}{2}\right]^3\right).$$

This term varies continuously around the source. Additional finite and persistent dilution use $A=e(1-c)(1-t)/(1-e)$, adding $-3\log(1+cA)$ or $-3\log(1+A)$ respectively. The baseline has prior probability $1/(1+v)$ and the other two each receive $v/[2(1+v)]$ for that transport shape. The observations update these weights. Each geographic fold recomputes the geometry and $v$ using only its training sites. Sparse directional coverage supplies uncertainty about thickness and reach. [Continuation implementation](../../src/empirical_isopach/models/wrapped_angular/geometry.py) · [Held-out results](../../comparisons/README.md)

## Run and inspect a fit

```sh
tephra-isopachs fit mazama --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

[Result files](../OUTPUTS.md) · [Numerical replay](../../benchmarks/wrapped_angular/README.md)

## Source gradient under review

The optional `--transport source-gradient` fit retains the all-bearing mean, angular prior, four source scales, observation policy and integration rules. It tests two changes to the joint likelihood. [Matched fits, maps and omissions](../../comparisons/wrapped-angular-covariance/source-gradient/README.md)

**Local direction.** The regional taper $h$ contains the inferred scale $s$. A broad source can suppress even a well sampled directional gradient in the first few kilometres. Add a single independent pair of standard normal coefficients $\beta$ to the Gaussian field. For physical chart position $p=(r\sin u,r\cos u)$ the extra log thickness is

$$
D(p)=G\,\frac{\beta^\mathsf{T}p}{\sqrt{r^2+B_0^2}}\,
\frac{L_*}{\sqrt{r^2+L_*^2}}\sqrt{1-(r/2R)^2},
\qquad L_*=\sqrt{B_1 B_2}=24\ \mathrm{km}.
$$

This is a random slope near the source. Its amplitude turns over between the first two radial bands and decays as $1/r$ before the spherical taper dominates. Its covariance is positive semidefinite by construction. It introduces no preferred bearing. The same sampled slope acts on the whole deposit, including in volume draws.

**How much directional information is available?** Use unique training positions with weights $w_i=[1-(r_i/B_1)^2]_+^2$ and coordinates $z_i=p_i/\sqrt{r_i^2+B_0^2}$. Subtract the weighted centroid so the level cannot stand in for a slope. Let $\lambda_1,\lambda_2$ be the eigenvalues of $\sum_i w_i(z_i-\bar z)(z_i-\bar z)^\mathsf{T}$. Set

$$G=\sqrt{\frac{\lambda_1}{\lambda_1+2}\frac{\lambda_2}{\lambda_2+2}}.$$

The ridge of two represents the information from two opposite unit vectors along each direction. Both dimensions must be sampled to give a large $G$. With fewer than three distinct sites in the window or a rank-deficient design, the gradient vanishes. This is a survey-dependent prior. A dense cluster can influence it, and a well sampled single transect can still fail to resolve a two-dimensional tilt. Coordinates alone set the weight anew in each training fold. All observations, including coincident sections, retain their likelihood factors.

**Local bed variability.** Short-range changes in vent geometry, topography and preservation can produce different thicknesses even at nearby sections. Let $n$ be the fitted log-scale bed scatter before the existing split into correlated and independent contributions. Add $3n^2w_i^2$ to the independent variance of each bed, both in fitting and in new-bed predictions. At zero distance this doubles the total bed standard deviation before known measurement error. It returns continuously to $n$ by $B_1=12$ km. The independent term is absent from primary thickness maps, their integrals and the cross-covariance between different beds. Reported measurement errors stay unchanged.

The band choices, the ridge and the twofold allowance are shared modelling assumptions. The window describes where section-to-section effects may matter. It does not locate a caldera margin. Every station can still influence regional parameters through the joint fit. If there is no training site inside 12 km, the fitted primary field reduces exactly to the released field. The model still allows extra variation for a future bed inside that radius. A survey gap supplies no evidence of non-deposition.

Use `--transport tilt-only` for the controlled sensitivity that keeps $D(p)$ and the standard bed covariance. The two experiments use the same posterior format, with the fitted support and the specific continuation recorded in each packet. Neither changes the default.

## Two transport reaches

All thirteen principal reconstructions use the all-bearing continuation. The two-reach comparison uses the 194-reading Campanian dataset. The subsequent field audit tests an Adriatic core on the common all-bearing method. [Thirteen-eruption comparison](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Adriatic constraint and matched forecasts](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

The optional `--transport two-reach` fit allows a compact background and an advected component to contribute to primary thickness simultaneously. If the advected component has core scale $s$ and downwind attenuation length $L$, the compact component uses the same core, zero drift and attenuation length $L_c=\min(L,\sqrt{sL})$. This takes the midpoint on the logarithmic distance scale when $s<L$. Both scales already occur in the advected transport profile. Both component profiles are normalized at the vent. The regional mean is the log of $(1-f)T_{\rm advected}+fT_{\rm compact}$. A shared wrapped residual field can turn or split the resulting footprint. The fraction $f$ describes the compact component's share of mean thickness at the source. An interpretation as a mass fraction or named eruption phase would require independent evidence.

The fit integrates a uniform prior on $f$ with three Gauss–Legendre nodes. Each field draw carries a single fraction across the whole Earth. The likelihood uses every training row with the same preserved-bed scatter, bounds and conditional volume calculation as the standard fit. The archived Campanian experiment records the earlier model's geographic sensitivity and field evidence. [Campanian experiment and survey atlas](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md)

```sh
tephra-isopachs fit campanian-ignimbrite --transport two-reach --output results/campanian-two-reach
```
