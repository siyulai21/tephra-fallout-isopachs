# Can a thick sector be inferred on the opposite flank?

**Development experiment, 20 December 2026.** The [Vesuvius 1631](../../eruptions/vesuvius-1631/README.md) map fails geological review. The experimental sector covariance improves the main direction, but still misses the proximal maximum and performs worse on several known deposits. **Decline adoption.** Keep the released field as a reproducible comparison with its warning. [Review of all 37 deposits](../../comparisons/visual-review.md)

![Vesuvius 1631 measurements, minimum thicknesses and median contours on matching frames](../../eruptions/vesuvius-1631/direction-review.png)

## Where the map loses support

The survey leaves a 214° gap across the south and west. This covers 59% of all bearings and contains **0.711 of 1.111 km³** in the released median field. The 4 cm line encloses 72 of 73 stations while reaching 54 km south, 50 km east and 35 km west. Its longest radius lies southeast. At 16 cm the map encloses just one of the 17 stations reporting that much fallout or more. Thick sections cluster east of the vent. The largest individual readings lie to the north. [Phase evidence and alternative interpretations](../../data/audits/vesuvius-1631/README.md#direction-and-proximal-fallout)

At 30 km, the released posterior mean of log thickness is 0.943 higher south than north. The first sine and cosine terms contribute +0.706, the transport mean +0.249 and higher harmonics −0.012. The first harmonic reverses sign across the vent. Consequently a thin northern sector can induce southern thickening without southern observations. The 48 and 192 km cores have 74% combined weight and attenuate the higher harmonics at local stations. This mechanism is plausible even with correct coordinates. The conditional probability of a thicker primary deposit south than east at 30 km is only 0.554. This compares paired points within the fitted Gaussian mixture. It says little about the actual wind.

## Candidate

Keep the [dispersed transport mean and bounded increments](dispersed-transport.md) of v9. For v10, replace the wrapped angular spectrum with a finite covariance on a circle. At full resolution the kernel is $K(\Delta)=\cos^{2p}(\Delta/2)$ with $p=8$ or $p=4$ in the two existing smoothness classes. Its Fourier weights are nonnegative. The constant variance is $\binom{2p}{p}/4^p$. The variance for each sine and cosine pair uses $2\binom{2p}{p-m}/4^p$ at order $m$.

Attenuate each pair by the existing polar taper to power $m$ using the 3 km inner band for every core. Match the old reference variance before the central continuation and increment bound. Omit the extra local dipole. This separates angular resolution from the range of thinning. The ideal kernel vanishes at 180°. Tapering, shared transport and conditioning still couple opposing rays. No wind direction, coastline mask, missing-sector zero or observation from the comparison literature enters the fit. The archived modes retain their original spectra.

## Same stations and held-out folds

All distances are outermost median crossings in equal-area kilometres. Bearings use a 1.5° grid clockwise from north. Misses at 4, 8 and 16 cm are counts below the level among 61, 41 and 17 qualifying measurements or reported minima respectively. These compare geometry on fitted sites. The separate held-out scores use the same row IDs, roles and partitions in all three fits.

| Vesuvius | 4 cm east / south / west | Longest bearing at 4 / 8 / 16 cm | Misses at 4 / 8 / 16 cm | Volume in gap |
|---|---|---|---|---|
| Release | 50 / 54 / 35 | 133.5° / 127.5° / 124.5° | 0 / 3 / 16 | 64.0% |
| Dispersed | 42 / 35 / 28 | 114° / 114° / 111° | 0 / 12 / 10 | 57.0% |
| Sector | 50 / 30 / 32 | 97.5° / 97.5° / 97.5° | 0 / 16 / 7 | 55.6% |

**Geological judgment.** The dispersed fit shortens the southern 4 cm radius but keeps a broad oval and misses much of the northeastern group at 8 cm. Sector brings the 16 cm line over more eastern beds in the proximal view. At intermediate scale the 8 cm contour pinches south of Nola, leaving T11bis (14 cm observed, 4.8 cm mapped) and nearby sites outside. At full extent the 4 cm line now leads east but also bulges northwest over poorly constrained ground. The sector fit puts 0.625 km³ in the unsurveyed wedge. Its median integral changes by only 1.3% relative to the release. Neither trial resolves the full shape.

| Vesuvius | Geographic score | Distal score | Quadrant score | Geographic minimum score | Distal beds underpredicted | Mean absolute distal log error |
|---|---:|---:|---:|---:|---:|---:|
| Release | 1.055 | 1.486 | 1.265 | 0.862 | 8/8 | 0.994 |
| Dispersed | 1.029 | 1.356 | 1.231 | 0.861 | 8/8 | 0.801 |
| Sector | 1.024 | 1.280 | 1.319 | 0.842 | 6/8 | 0.586 |

Scores are equal-fold negative log scores on measurements, except for one-sided minimum events. Lower is better. All three cover 100% of measured beds in nominal 95% intervals on these splits. Sector improves distal prediction and worsens quadrant transfer. The eastern holdout cannot validate the southern extension.

| Vesuvius (km³) | Median map | Q25–Q75 map integrals | Conditional 95% draws | Exponential | Power law | Weibull |
|---|---:|---:|---:|---:|---:|---:|
| Release | 1.111 | 0.413–3.976 | 0.311–4,573 | 0.790 | 650 | 0.786 |
| Dispersed | 1.168 | 0.509–3.148 | 0.394–47.8 | 0.477 | 97.0 | 0.511 |
| Sector | 1.125 | 0.462–3.236 | 0.386–43.5 | 0.519 | 88.4 | 0.490 |

The principal thickness–√area calculations use each map’s own contour areas. Map integration and draw checks pass for the three Vesuvius fits and both El Chichón fits. The upper tails, especially the released conditional interval and power-law extrapolations, remain unsuitable as physical bounds.

## Attempts to falsify the change

* **Influential sections.** Omit T97, T11bis or Monticchio individually. The release's 4 cm southern crossing moves from 54 km to about 60, 40 or 48 km respectively. Sector moves from 30 to 36, 26 or 31 km. These exploratory distances interpolate log thickness along 55 log-spaced radii from 1 to 150 km.
* **Somma rim.** The published two-unit minimum is 110 cm. At the relative position 1.8 km, 55°, the three fits give 21, 31 and 23 cm. Even adding the proxy minimum to training raises the release and sector predictions to only 45 and 47 cm. Using 97 cm from Unit II alone gives 41 and 42 cm. Resolve the source registration and test the central thinning assumption before using either fit to reconstruct the proximal section.
* **[El Chichón 1982](../../eruptions/el-chichon-1982/README.md).** The sector trial brings all 16 readings ≥4 cm inside the 4 cm line, up from 11. In the close view the contours crowd the northwest flank. The intermediate 4 cm loop develops a southwest lobe. The 1 cm tip moves from 57 km at 211.5° to 67 km at 223.5°. The single distant west-southwest station leaves this lobe poorly tested. Median volume rises from 0.274 to 0.359 km³. The distal score improves from 1.287 to 1.040, yet geographic score worsens from 1.087 to 1.189 and coverage declines from 96.9% to 95.3%. The largest angular gap alone misses this problem.
* **Known deposits.** Use one fixed seed (72437), single, forked, secondary-maximum, diffuse and circular fields. Remove three of twelve stations per ring at random or around the nominal dispersal direction. Each fit uses 72 readings with the same noise realization and 0.2 cm detection rule. Compare the latent median with truth at 72 bearings and radii 4, 12, 32, 64 and 128 km. Each probe counts once per threshold. Results describe this design, with no area weighting or independent replication.

| Survey | Fit | Mean absolute log error | Excess inclusions | Missed inclusions |
|---|---|---:|---:|---:|
| Random | Dispersed | 0.551 | 157 | 93 |
| Random | Sector | 0.559 | 133 | 106 |
| Missing sector | Dispersed | 0.409 | 73 | 79 |
| Missing sector | Sector | 0.555 | 86 | 153 |

The missing-sector fork improves from 0.533 to 0.381 mean absolute log error. The circular control deteriorates from 0.137 to 0.745. All 20 synthetic fits pass numerical screening. Reject a universal replacement. Test a mixture that can retain radial symmetry on unexposed deposits with independent flank controls.

## Replay

Start from the [reference edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/cbc4952db35e5739ca2db5de1a9c6ae22017112b) for the published plates. With the implementation in this edition, use new destinations with the same input hashes.

```sh
for mode in dispersed-transport sector-covariance
do
  tephra-isopachs fit vesuvius-1631 --numerics accelerated --transport "$mode" --output "results/1631-$mode"
  python -m benchmarks.compare_transport "results/$mode.csv" --transport "$mode" --contours
done
tephra-isopachs fit el-chichon-1982 --numerics accelerated --transport sector-covariance --output results/chichon-sector
```

Use [case_rows](../../benchmarks/wrapped_angular/field_validation.py) on each output folder. For each [median grid](../../src/empirical_isopach/visualization/deposit_field.py) query the accepted chart coordinates with `10 ** field.at_xy(*data.xy.T)` and bearings with `field.outer_crossings(cm)`. Pass `field` and `data.xy * [1 / field.axis, field.axis]` to [largest_gap](../../benchmarks/wrapped_angular/survey_extent.py). For the contrast, weight each component's transported mean and coefficient dot products by its posterior weight at south minus north. The first harmonic occupies the two seven-column blocks after the intercept and seven radial columns.
