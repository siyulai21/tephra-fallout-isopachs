# Wrapped angular covariance

The model estimates primary fallout thickness across Earth. Regional thinning can change with distance and bearing. A separately conditioned source-area contribution allows nearby rim sections to differ by orders of magnitude without extending their influence along an unsampled bearing. The same likelihood, priors and source-partition rule apply to every eruption. The maps show one thickness field across all levels. [Matched results and three-scale review](../../comparisons/README.md)

## Regional thickness

Work in vent-centred WGS84 Lambert azimuthal equal-area coordinates. Rescale the two chart axes to the authalic disk. Write $r$ for the disk radius in km, $R$ for the authalic Earth radius, $u$ for the bearing, $s$ for a source scale and $q=\sqrt{s^2+r^2}$. The angular taper $h=(r/q)\sqrt{1-(r/2R)^2}$ removes the bearing singularities at the source and antipode.

The conditional mean is an advected, attenuating source kernel. With bearing $b$, reach $L$, eccentricity $e$, $\alpha=1/[L(1-e)]$ and along-fan distance $d=r\cos(u-b)\sqrt{1-(r/2R)^2}$, it is

$$m=\log 100+\log[(1+\alpha q)/(1+\alpha s)]-3\log(q/s)-\alpha(q-s-ed).$$

Mix over six reaches from 30 to 10,000 km, four eccentricities and four core scales. An isotropic candidate carries the same mass as all 16 bearings of any one directional eccentricity at that reach. These scales define priors and do not set an outer deposit boundary.

A Gaussian correction to log thickness uses seven cumulative transitions $g_j(r)=r^2/(r^2+B_j^2)$, with $B_j=3\,4^j$ km and $j=0,\ldots,6$. For each transition the angular covariance has Fourier coefficients proportional to $\exp(-m^2\ell^2/2)$ through order eight. Independent normal sine and cosine coefficients for each order multiply $g_j h^m$. A shared intercept and the radial terms permit azimuthally uniform deposition. The angular length matches the mean-square derivative of a three-harmonic reference. Normalization preserves the reference variance at every radius. Signed cumulative increments can bend or broaden a dispersal fan and permit overlapping lobes. The posterior can also admit a local maximum away from the vent. [Basis and prior weights](../../src/empirical_isopach/models/wrapped_angular/geometry.py)

## What a site measures

The exterior likelihood distinguishes primary thickness from a preserved section. It integrates over independent log scatter and an optional Matérn-3/2 covariance of local bed residuals on spherical chords. These residuals contribute to predicting a new observed bed. The primary isopach integrates the regional coefficients. Measurements and reported minima have the same point likelihood, upper limits use a cumulative probability, and ranges use the probability between both endpoints. No value is assigned to unsampled ground. [Observation policy](reported-minimum-fitting.md)

Where an eruption has an independently mapped source area, its centroid and second moments define an elliptical coordinate system. Inside twice the mapped radius, each regional realization conditions a nonnegative tapered Gaussian excess with a free centre, width and amplitude, a half-probability spike at zero and Student-t section scatter. Interior stations update only this local process. A mapped source without an interior observation uses the regional field in the published reconstruction. The solver integrates the joint regional thickness and centroid amplitude where a local component is conditioned. Sakurajima–Satsuma and custom surveys without a matched source record use the regional field throughout. Equivalent numeric input at the same vent retains its mapped area when a reported minimum is relabelled. [Source records, provenance and uncertainty](../../src/empirical_isopach/assets/wrapped-source-areas.json)

## Inference and volume

The released all-bearing fit screens 225,792 combinations of regional geometry, covariance and observation scatter. The two-reach fit screens 677,376 combinations. Gaussian conditioning gives the exact point likelihood. A marginal screen retains at least 99.999% of its proposal mass. The code recomputes correlated bounded-event likelihoods for retained candidates, uses two independently scrambled importance populations to correct the bounded Gaussian proposal, and records residuals, effective sample sizes and evidence differences. [Regional inference](../../src/empirical_isopach/models/wrapped_angular/regional.py) · [Conditional source fit](../../src/empirical_isopach/models/wrapped_angular/fitting.py)

The principal bulk volume integrates the pointwise median primary thickness over the physical Earth. Integrated pointwise quartiles accompany that estimate. A separate 95% interval integrates coherent fields, each with one set of regional coefficients and its conditionally paired source contribution. The source-area map calculation pairs each stored regional field with 25 local samples. The whole-field interval uses two larger independent populations at 256, 1,024, 4,096 and up to 16,384 draws per population. Each draw receives its own conditional source excess. Both interval endpoints and the median must stabilize under spatial integration, sampling refinement and comparison of the populations. The volume computation uses positive quadrature in disk annuli and an independent Bessel integral for the local excess of each draw. The published map is also integrated on its polar grid and checked with independently scrambled coordinates. The recorded annulus at the farthest station exposes the contribution beyond the survey. [Earth integrals](../../src/empirical_isopach/models/wrapped_angular/integrate.py) · [Alternative distal laws](wrapped-volume.md)

[Source-region selection, contour eligibility and four global volume estimates](wrapped-volume.md) · [Current results and thickness–√area atlas](../../eruptions/README.md)

## All-bearing continuation and source partition

For a mapped areal source, the station partition uses the evidence available in each training set. An envelope joining possible outlets supplies candidate locations. Its interior stations still inform regional thinning. When there is an areal source but the training set supplies no local observation, the regional field supplies its thickness. [Source geometry and partition](wrapped-volume.md)

For each transport shape with bearing $b$, exterior training positions give an opposing-bearing interpolation variance $v$ between zero and one. Write $c=s/q$ and $t=d/q$, with the projection and kernel above. All candidate transport means receive the finite-source addition

$$-3\log\!\left(1+v\frac{e}{1-e}c(1-c)\left[\frac{1-t}{2}\right]^3\right).$$

This term varies continuously around the source. Additional finite and persistent dilution use $A=e(1-c)(1-t)/(1-e)$, adding $-3\log(1+cA)$ or $-3\log(1+A)$ respectively. The baseline has prior probability $1/(1+v)$ and the other two each receive $v/[2(1+v)]$ for that transport shape. The observations update these weights. Each geographic fold recomputes the geometry and $v$ using only its training sites. Sparse directional coverage supplies uncertainty about thickness and reach. [Continuation implementation](../../src/empirical_isopach/models/wrapped_angular/geometry.py) · [Held-out results](../../comparisons/README.md)

## Run and inspect a fit

```sh
tephra-isopachs fit mazama --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

[Result files](../OUTPUTS.md) · [Numerical replay](../../benchmarks/wrapped_angular/README.md)

## Two transport reaches

All thirteen principal reconstructions use the all-bearing continuation. The two-reach comparison uses the 194-reading Campanian dataset. The subsequent field audit tests an Adriatic core on the common all-bearing method. [Thirteen-eruption comparison](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Adriatic constraint and matched forecasts](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

The optional `--transport two-reach` fit allows a compact background and an advected component to contribute to primary thickness simultaneously. If the advected component has core scale $s$ and downwind attenuation length $L$, the compact component uses the same core, zero drift and attenuation length $L_c=\min(L,\sqrt{sL})$. This takes the midpoint on the logarithmic distance scale when $s<L$. Both scales already occur in the advected transport profile. Both component profiles are normalized at the vent. The regional mean is the log of $(1-f)T_{\rm advected}+fT_{\rm compact}$. A shared wrapped residual field can turn or split the resulting footprint. The fraction $f$ describes the modeled regional thickness at the source, before the separately conditioned source-area contribution. Its interpretation as a mass fraction or an identification with a named eruption phase would require independent evidence.

The fit integrates a uniform prior on $f$ with three Gauss–Legendre nodes. Each field draw carries a single fraction across the whole Earth. The likelihood retains the same source separation, preserved-bed scatter, bounds and conditional volume calculation as the released fit. The compact attenuation length is a structural assumption. A wind reconstruction or grain-size inversion could provide an independent test. The comparison reports the geographic sensitivity and published site evidence for interpreting an unsampled flank. [Campanian experiment and survey atlas](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md)

```sh
tephra-isopachs fit campanian-ignimbrite --transport two-reach --output results/campanian-two-reach
```
